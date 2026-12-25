shader_type spatial;
render_mode cull_disabled, depth_draw_opaque;

// Standalone HD-2D Volumetric Character Shader (M3-ZeroRim AgX + Sharp Cell + Blade Glint + Classic Fallback)
// Designed for Godot 4.3+ Sprite3D / QuadMesh characters paired with `bake_normals_v2.py`:
// - Unpacks lossless per-cell soft volume normals + 4-bit rim + 3-bit metallic specular from Alpha (128..248)
// - Falls back automatically to real-time silhouette bevel normals when `has_normal_tex = false`
// - Wave 1A AgX-calibrated M3-ZeroRim default (`use_m3_lighting = true, rim_strength = 0.0, grounding_ao = 0.24`):
//   hyperbolic highlight shoulder (`slope / (1.0 + 0.50 * lum)`), directional bright-albedo damping,
//   soft outer dark ink without grey washout, and metallic blade protection from foot AO.
// - Optional `sharp_cell_enabled` premultiplied border reconstruction eliminates diagonal pixel crawl while
//   locking ink, metallic blades, and normal lookups strictly to the nearest-neighbor cell center.
// - Optional single-event directional `hd2d_edge_reflection` blade glint (zero persistent emission).
// - Important: import `_normal.png` with `compress/mode=0`, `compress/normal_map=0`,
//   `mipmaps/generate=false`, and `process/fix_alpha_border=false`.

uniform sampler2D albedo_tex : source_color, filter_nearest;
uniform sampler2D normal_tex : filter_nearest;
uniform bool sharp_cell_enabled = false;
uniform bool has_normal_tex = false;

uniform sampler2D cloth_mask_tex : filter_nearest;
uniform bool has_cloth_mask = false;
uniform bool cloth_recolor_enabled = false;
uniform vec4 cloth_primary_color : source_color = vec4(0.45, 0.52, 0.55, 1.0);
uniform vec4 cloth_trim_color : source_color = vec4(0.32, 0.25, 0.20, 1.0);
uniform float cloth_base_lum : hint_range(0.15, 0.95) = 0.34;
uniform float cloth_trim_base_lum : hint_range(0.15, 0.95) = 0.34;
uniform float armor_metallic_boost : hint_range(0.0, 1.0) = 0.0;

uniform vec4 sprite_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform vec4 atlas_uv_rect = vec4(0.0, 0.0, 1.0, 1.0);
uniform bool flipped_h = false;

uniform bool use_m3_lighting = true;
// Time-of-day tint presets:
//   Day  : vec3(1.03, 0.96, 0.82)
//   Dusk : vec3(1.04, 0.94, 0.78)
//   Night: vec3(0.88, 0.94, 1.06)
uniform vec3 daylight_warm_tint = vec3(1.03, 0.96, 0.82);

uniform float normal_strength : hint_range(0.0, 2.0) = 1.24;
uniform float rim_strength : hint_range(0.0, 2.0) = 0.0;
uniform float grounding_ao : hint_range(0.0, 0.5) = 0.24;
uniform float zenith_lift : hint_range(0.0, 0.3) = 0.06;
uniform float fabric_contrast : hint_range(0.9, 1.4) = 1.15;
uniform float hit_flash_mix : hint_range(0.0, 1.0) = 0.0;

// Optional single-event directional blade glint (driven by explicit blade_mask; zero persistent emission).
uniform sampler2D blade_mask : hint_default_black, filter_nearest, repeat_disable;
uniform bool blade_glint_enabled = false;
uniform vec4 blade_axis = vec4(0.0, 0.0, 1.0, 1.0);
uniform float blade_progress : hint_range(0.0, 1.0) = 0.0;
// xyz = light direction (when w <= 0) or world light position (when w > 0 = point range).
uniform vec4 blade_light = vec4(0.35, 0.80, 0.48, 0.0);
// rgb = light color, a = radiance multiplier (0 disables reflection).
uniform vec4 blade_radiance = vec4(1.0, 0.96, 0.88, 0.0);
uniform float blade_falloff = 1.5;

const vec3 M3_LUMA = vec3(0.2126, 0.7152, 0.0722);
const ivec2 M3_OFFSETS[4] = ivec2[4](ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1));

varying vec3 v_right_vs;
varying vec3 v_up_vs;
varying vec3 v_front_vs;

bool hd2d_bayer4_should_discard(vec2 fragcoord_xy, float alpha_val) {
	if (alpha_val >= 0.999) {
		return false;
	}
	const float BAYER4[16] = float[16](
		0.0, 8.0, 2.0, 10.0,
		12.0, 4.0, 14.0, 6.0,
		3.0, 11.0, 1.0, 9.0,
		15.0, 7.0, 13.0, 5.0
	);
	ivec2 bp = ivec2(mod(fragcoord_xy, 4.0));
	float threshold = (BAYER4[bp.y * 4 + bp.x] + 0.5) / 16.0;
	return alpha_val <= threshold;
}

// Reconstruct color only across narrow texel borders; clamp all 4 taps inside the active atlas cell.
vec4 cell_premul(vec2 point, vec2 lo, vec2 hi) {
	vec4 tap = textureLod(albedo_tex, clamp(point, lo, hi), 0.0);
	return vec4(tap.rgb * tap.a, tap.a);
}

vec4 sample_sharp_cell_rgba(vec2 uv, vec4 cell) {
	vec2 size = max(vec2(textureSize(albedo_tex, 0)), vec2(1.0));
	vec2 step_uv = 1.0 / size;
	vec2 lo = cell.xy + 0.5 * step_uv;
	vec2 hi = max(lo, cell.xy + cell.zw - 0.5 * step_uv);
	vec2 pixel = clamp(uv, lo, hi) * size - 0.5;
	vec2 first = (floor(pixel) + 0.5) * step_uv;
	vec2 w = smoothstep(vec2(0.29), vec2(0.71), fract(pixel));
	vec4 upper = mix(cell_premul(first, lo, hi), cell_premul(first + vec2(step_uv.x, 0.0), lo, hi), w.x);
	vec4 lower = mix(cell_premul(first + vec2(0.0, step_uv.y), lo, hi), cell_premul(first + step_uv, lo, hi), w.x);
	vec4 sum = mix(upper, lower, w.y);
	return vec4(sum.rgb / max(sum.a, 0.0001), sum.a);
}

float hd2d_m3_spec(vec4 packed_normal) {
	return mod(max(0.0, floor(packed_normal.a * 255.0 + 0.5) - 128.0), 8.0) / 7.0;
}

vec3 hd2d_apply_character_surface_shading_m3(
	vec3 base, vec2 local_uv, float eff_lum, bool ink, float zenith, float ao,
	inout float rim_mask, inout float spec_mask
) {
	float body_v = clamp((local_uv.y - 0.16) / 0.64, 0.0, 1.0);
	if (ink) {
		rim_mask = 0.0;
		spec_mask = 0.0;
		return base * mix(1.0, 0.80, smoothstep(0.5, 1.0, body_v));
	}
	float cloth_mask = 1.0 - smoothstep(0.20, 0.42, eff_lum);
	float top_boost = 1.0 + zenith * (1.0 - smoothstep(0.0, 0.40, body_v));
	float bottom_ao = spec_mask > 0.35 ? 1.0 : 1.0 - ao * smoothstep(0.52, 1.0, body_v);
	rim_mask *= 1.0 - 0.74 * smoothstep(0.24, 0.56, eff_lum);
	return base * mix(1.0, top_boost, cloth_mask) * bottom_ao;
}

vec3 hd2d_m3_ink(vec3 col, vec2 local_uv, vec3 sum_nb, float w_nb) {
	vec3 ink = vec3(0.022, 0.015, 0.010);
	if (w_nb > 0.0) {
		ink = mix(ink, (sum_nb / w_nb) * 0.16, 0.35);
	}
	return mix(col, ink * (local_uv.y < 0.52 ? 1.18 : 1.0), 0.55);
}

vec3 hd2d_m3_finish(vec3 col, bool is_metal) {
	if (is_metal) {
		return col * mix(vec3(1.0), daylight_warm_tint, 0.25) * 0.96;
	}
	// Preserve shadow folds while softly rolling off highlights for AgX tonemapping headroom.
	float lum = dot(col, M3_LUMA);
	float protect = smoothstep(0.015, 0.095, lum);
	float slope = mix(1.00, 0.94, protect);
	col *= mix(vec3(1.0, 0.99, 0.96), daylight_warm_tint, protect) * slope / (1.0 + 0.50 * lum);
	return mix(vec3(dot(col, M3_LUMA)), col, mix(1.0, 1.095, protect));
}

vec3 hd2d_edge_reflection(
	vec2 local_uv, bool normal_valid, vec3 normal_eye, vec3 world_pos, mat4 view_matrix, vec3 view_dir
) {
	if (!blade_glint_enabled || !normal_valid || blade_radiance.a <= 0.0 || blade_progress <= 0.0 || blade_progress >= 1.0) {
		return vec3(0.0);
	}
	float coverage = textureLod(blade_mask, local_uv, 0.0).r;
	if (coverage <= 0.0) {
		return vec3(0.0);
	}
	vec2 axis = blade_axis.zw - blade_axis.xy;
	float s = dot(local_uv - blade_axis.xy, axis) / max(dot(axis, axis), 0.0001);
	float band = 1.0 - smoothstep(0.075, 0.155, abs(s - blade_progress));
	float event = smoothstep(0.0, 0.14, blade_progress) * (1.0 - smoothstep(0.86, 1.0, blade_progress));
	vec3 light = blade_light.xyz;
	vec3 energy = blade_radiance.rgb * blade_radiance.a;
	if (blade_light.w > 0.0) {
		light -= world_pos;
		float d = max(0.001, length(light));
		float cut = clamp(1.0 - pow(d / blade_light.w, 4.0), 0.0, 1.0);
		energy *= cut * cut / max(1.0, pow(d, blade_falloff));
	}
	vec3 incident = normalize(mat3(view_matrix) * light);
	vec3 half_vector = view_dir + incident;
	float reflection = max(0.0, dot(normal_eye, half_vector)) / max(0.001, length(half_vector));
	return min(vec3(0.29), 0.34 * energy * coverage * band * event * pow(reflection, 8.0));
}

void hd2d_eval_character_light_m3(
	vec3 n, vec3 l, vec3 v, vec3 front, vec3 light_color, float attenuation,
	float rim_mask, float spec_mask, vec3 albedo, out vec3 diff_add, out vec3 spec_add
) {
	float wrapped = clamp((dot(n, l) + 0.14) / 1.14, 0.0, 1.0);
	float sculpted = mix(wrapped, smoothstep(0.08, 0.84, wrapped), 0.52) * 0.94;
	float energy = max(sculpted, clamp((-dot(front, l) + 0.15) * 0.20, 0.0, 0.18));
	float mid = smoothstep(0.31 - 0.038, 0.31 + 0.038, energy);
	float sun = smoothstep(0.71 - 0.038, 0.71 + 0.038, energy);
	vec3 ramp = mix(vec3(0.095, 0.149, 0.215), vec3(0.52), mid);
	diff_add = mix(ramp, vec3(0.966, 0.914, 0.842), sun) * attenuation * light_color / PI;
	spec_add = vec3(0.0);
	if (rim_mask > 0.01) {
		float side = clamp(dot(normalize(n - front * 0.52), l), 0.0, 1.0);
		float back = clamp(-dot(front, l), 0.0, 1.0) * 0.90;
		float rim = rim_mask * pow(max(side, back), 1.35);
		vec3 capped = min(rim * attenuation * light_color * 0.14, vec3(0.12));
		spec_add += capped * mix(vec3(0.35), albedo + vec3(0.25), 0.5);
	}
	if (spec_mask > 0.15) {
		float hit = pow(max(dot(n, normalize(l + v)), 0.0), 22.0);
		spec_add += spec_mask * hit * attenuation * light_color * 0.34;
	}
}

vec3 volume_m3_edge(vec3 col, vec2 uv, vec2 local_uv, bool is_metal) {
	vec2 texel = 1.0 / max(vec2(textureSize(albedo_tex, 0)), vec2(1.0));
	vec2 uv_min = atlas_uv_rect.xy + texel * 0.5;
	vec2 uv_max = atlas_uv_rect.xy + atlas_uv_rect.zw - texel * 0.5;
	float min_alpha = 1.0;
	for (int i = 0; i < 4; i++) {
		vec2 p = clamp(uv + vec2(M3_OFFSETS[i]) * texel, uv_min, uv_max);
		min_alpha = min(min_alpha, texture(albedo_tex, p).a);
	}
	bool is_edge = min_alpha < 0.45;
	if (is_edge && dot(col, M3_LUMA) < 0.045 && !is_metal) {
		vec3 sum_nb = vec3(0.0);
		float w_nb = 0.0;
		for (int i = 0; i < 4; i++) {
			vec2 p = clamp(uv + vec2(M3_OFFSETS[i]) * texel, uv_min, uv_max);
			vec4 nb = texture(albedo_tex, p);
			if (nb.a > 0.5) {
				if (has_normal_tex && hd2d_m3_spec(texture(normal_tex, p)) > 0.35) {
					return col;
				}
				if (dot(nb.rgb, M3_LUMA) > 0.05) {
					sum_nb += nb.rgb;
					w_nb += 1.0;
				}
			}
		}
		return hd2d_m3_ink(col, local_uv, sum_nb, w_nb);
	}
	return col;
}

void vertex() {
	v_right_vs = normalize((MODELVIEW_MATRIX * vec4(1.0, 0.0, 0.0, 0.0)).xyz);
	v_up_vs = normalize((MODELVIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
	v_front_vs = normalize((MODELVIEW_MATRIX * vec4(0.0, 0.0, 1.0, 0.0)).xyz);
}

void fragment() {
	vec2 uv_min = atlas_uv_rect.xy;
	vec2 uv_size = max(atlas_uv_rect.zw, vec2(0.0001));
	vec2 uv_max = uv_min + uv_size;
	vec2 local_uv = clamp((UV - uv_min) / uv_size, vec2(0.0), vec2(1.0));
	vec2 center_uv = UV;
	if (sharp_cell_enabled) {
		vec2 inset = 0.5 / max(vec2(textureSize(albedo_tex, 0)), vec2(1.0));
		uv_min += inset;
		uv_max = max(uv_min, uv_max - inset);
		center_uv = clamp(UV, uv_min, uv_max);
	}

	vec4 tex = texture(albedo_tex, center_uv);
	if (tex.a < 0.45) {
		discard;
	}
	if (hd2d_bayer4_should_discard(FRAGCOORD.xy, sprite_tint.a)) {
		discard;
	}

	float real_x = flipped_h ? (1.0 - local_uv.x) : local_uv.x;
	float lum = dot(tex.rgb, M3_LUMA);
	bool is_ink_outline = lum < 0.022;

	vec3 n_ts = vec3(0.0, 0.18, 1.0);
	float rim_mask = 0.0;
	float spec_mask = 0.08;

	if (has_normal_tex) {
		vec4 nm = texture(normal_tex, center_uv);
		n_ts = nm.rgb * 2.0 - 1.0;
		if (flipped_h) {
			n_ts.x = -n_ts.x;
		}
		n_ts.xy *= normal_strength;
		n_ts = normalize(n_ts);

		float a255 = max(0.0, floor(nm.a * 255.0 + 0.5) - 128.0);
		rim_mask = clamp(floor(a255 / 8.0) / 15.0, 0.0, 1.0) * rim_strength;
		spec_mask = clamp(mod(a255, 8.0) / 7.0, 0.0, 1.0);
	} else {
		vec2 texel = 1.0 / max(vec2(textureSize(albedo_tex, 0)), vec2(1.0));
		float sign_u = flipped_h ? -1.0 : 1.0;
		float a_l = texture(albedo_tex, clamp(UV - vec2(texel.x * 1.6 * sign_u, 0.0), uv_min, uv_max)).a;
		float a_r = texture(albedo_tex, clamp(UV + vec2(texel.x * 1.6 * sign_u, 0.0), uv_min, uv_max)).a;
		float a_u = texture(albedo_tex, clamp(UV - vec2(0.0, texel.y * 1.6), uv_min, uv_max)).a;
		float a_d = texture(albedo_tex, clamp(UV + vec2(0.0, texel.y * 1.6), uv_min, uv_max)).a;

		float bevel_x = (a_l - a_r) * 0.85;
		float bevel_y = (a_d - a_u) * 0.85;
		float cyl_x = clamp((real_x - 0.5) * 1.45, -0.75, 0.75);
		float crown_y = mix(0.42, -0.12, clamp((local_uv.y - 0.18) / 0.65, 0.0, 1.0));
		n_ts = normalize(vec3((bevel_x + cyl_x * 0.55) * normal_strength, (bevel_y + crown_y) * normal_strength, 1.0));

		float min_nb_a = min(min(a_l, a_r), min(a_u, a_d));
		float edge_band = step(min_nb_a, 0.75) * (is_ink_outline ? 0.0 : 1.0);
		rim_mask = edge_band * clamp(1.15 - local_uv.y * 0.95, 0.15, 1.0) * rim_strength;
	}

	float body_v = clamp((local_uv.y - 0.16) / 0.64, 0.0, 1.0);
	float top_boost = 1.0 + zenith_lift * (1.0 - smoothstep(0.0, 0.40, body_v));
	float bottom_ao = 1.0 - grounding_ao * smoothstep(0.52, 1.0, body_v);

	vec3 base_rgb = tex.rgb;
	// Keep ink lines, metallic blades, and normal lookups on the exact center texel.
	if (sharp_cell_enabled && !is_ink_outline && spec_mask <= 0.35) {
		vec3 sharp = sample_sharp_cell_rgba(UV, atlas_uv_rect).rgb;
		base_rgb = mix(tex.rgb, sharp, 0.74);
	}
	float eff_lum = lum;
	if (!is_ink_outline && has_cloth_mask) {
		vec4 cm = texture(cloth_mask_tex, center_uv);
		float w_sum = cm.r + cm.g;
		if (cloth_recolor_enabled && w_sum > 0.02) {
			float w_denom = max(w_sum, 1.0);
			float w_prim = cm.r / w_denom;
			float w_trim = cm.g / w_denom;
			float w_blend = clamp(w_sum, 0.0, 1.0);
			float w_norm = max(w_prim + w_trim, 0.001);
			float eff_base_lum = max((cloth_base_lum * w_prim + cloth_trim_base_lum * w_trim) / w_norm, 0.15);
			float srgb_lum = pow(max(lum, 0.0001), 1.0 / 2.2);
			float shade_ratio = clamp(srgb_lum / eff_base_lum, 0.30, 1.72);
			float lin_shade = pow(shade_ratio, 1.65);
			vec3 target_tint = (cloth_primary_color.rgb * w_prim + cloth_trim_color.rgb * w_trim) / w_norm;
			float shade_gain = mix(lin_shade, 1.0 + (lin_shade - 1.0) * 0.65, 0.20);
			vec3 shaded_target = target_tint * shade_gain;
			base_rgb = clamp(mix(base_rgb, shaded_target, w_blend), vec3(0.0), vec3(1.0));
			eff_lum = dot(base_rgb, M3_LUMA);
		}
		spec_mask = clamp(spec_mask + max(cm.b, cm.r * 0.65) * armor_metallic_boost, 0.0, 1.0);
	}

	vec3 col = base_rgb * sprite_tint.rgb;
	if (use_m3_lighting) {
		col = hd2d_apply_character_surface_shading_m3(
			col, local_uv, eff_lum, is_ink_outline, zenith_lift, grounding_ao, rim_mask, spec_mask
		);
		bool is_metal = spec_mask > 0.35;
		col = hd2d_m3_finish(volume_m3_edge(col, center_uv, local_uv, is_metal), is_metal);
	} else if (!is_ink_outline) {
		float cloth_mask = 1.0 - smoothstep(0.20, 0.42, eff_lum);
		vec3 pivot = vec3(0.10);
		vec3 contrasted = max(vec3(0.0), pivot + (col - pivot) * fabric_contrast);
		col = mix(col, contrasted, cloth_mask);
		col *= mix(1.0, top_boost, cloth_mask) * bottom_ao;
		rim_mask *= (1.0 - 0.74 * smoothstep(0.24, 0.56, eff_lum));
	} else {
		col *= mix(1.0, 0.80, smoothstep(0.5, 1.0, body_v));
		rim_mask = 0.0;
		spec_mask = 0.0;
	}

	vec3 world_like_n = normalize(v_right_vs * n_ts.x + v_up_vs * n_ts.y + v_front_vs * n_ts.z);
	if (!FRONT_FACING) {
		world_like_n = -world_like_n;
	}
	NORMAL = world_like_n;

	ALBEDO = col;
	vec3 world_pos = (INV_VIEW_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec3 emit_col = hd2d_edge_reflection(local_uv, has_normal_tex, NORMAL, world_pos, VIEW_MATRIX, VIEW);
	if (hit_flash_mix > 0.001) {
		float hf = clamp(hit_flash_mix, 0.0, 1.0);
		ALBEDO = mix(ALBEDO, vec3(1.0), hf);
		emit_col = mix(emit_col, vec3(0.75), hf);
	}
	if (emit_col.r > 0.0001 || emit_col.g > 0.0001 || emit_col.b > 0.0001) {
		EMISSION = emit_col;
	}

	ROUGHNESS = use_m3_lighting && spec_mask <= 0.35 ? 0.92 : mix(0.88, 0.36, spec_mask);
	METALLIC = 0.0;
	SPECULAR = use_m3_lighting && spec_mask <= 0.35 ? 0.05 : 0.25;
	BACKLIGHT = vec3(rim_mask, spec_mask, 0.0);
}

void light() {
	vec3 incident = LIGHT_COLOR;
	if (use_m3_lighting && LIGHT_IS_DIRECTIONAL) {
		incident *= 1.0 - 0.47 * smoothstep(0.035, 0.20, dot(ALBEDO, M3_LUMA));
	}
	if (use_m3_lighting) {
		vec3 diff_add;
		vec3 spec_add;
		hd2d_eval_character_light_m3(
			NORMAL, LIGHT, VIEW, v_front_vs, incident,
			ATTENUATION, BACKLIGHT.r, BACKLIGHT.g, ALBEDO, diff_add, spec_add
		);
		DIFFUSE_LIGHT += diff_add;
		SPECULAR_LIGHT += spec_add;
	} else {
		float rim_mask = BACKLIGHT.r;
		float spec_mask = BACKLIGHT.g;
		float wrapped = clamp((dot(NORMAL, LIGHT) + 0.14) / 1.14, 0.0, 1.0);
		float sculpted = mix(wrapped, smoothstep(0.08, 0.84, wrapped), 0.52) * 0.94;
		float back_wrap = clamp((-dot(v_front_vs, LIGHT) + 0.15) * 0.20, 0.0, 0.18);
		DIFFUSE_LIGHT += max(sculpted, back_wrap) * ATTENUATION * incident / PI;
		if (rim_mask > 0.01) {
			vec3 contour_out = normalize(NORMAL - v_front_vs * 0.52);
			float rim_align = max(clamp(dot(contour_out, LIGHT), 0.0, 1.0), clamp(-dot(v_front_vs, LIGHT), 0.0, 1.0) * 0.90);
			SPECULAR_LIGHT += rim_mask * pow(rim_align, 1.35) * ATTENUATION * incident * 0.36;
		}
		if (spec_mask > 0.15) {
			float spec_hit = pow(max(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0), 22.0);
			SPECULAR_LIGHT += spec_mask * spec_hit * ATTENUATION * incident * 0.34;
		}
	}
}
