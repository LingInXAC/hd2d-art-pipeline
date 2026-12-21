shader_type spatial;
render_mode cull_disabled, depth_draw_opaque, diffuse_burley, specular_schlick_ggx;

// Standalone HD-2D 3D-to-Pixel Surface Shader (Godot 4.3+)
// Unifies high-poly AI-generated (Tripo) or Blender-authored 3D GLB buildings & props
// with 2D pixel sprites via virtual texel quantization, wide-footprint sharpening,
// sqrt-luma posterization, subtle grazing ink edges, and ground contact AO.
// Tip: For closed solid buildings, change `cull_disabled` to `cull_back` to halve overdraw.

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform bool has_normal_tex = false;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform float normal_strength = 0.35;
uniform vec4 albedo_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform float virtual_texels = 580.0;
uniform float pixel_sharpness = 0.34;
uniform float ink_edge_strength = 0.024;
uniform float roughness_val = 0.94;
uniform float metallic_val : hint_range(0.0, 1.0) = 0.0;
uniform float specular_val : hint_range(0.0, 1.0) = 0.20;
uniform float alpha_fade : hint_range(0.0, 1.0) = 1.0;

uniform float posterize_levels = 40.0;
uniform float posterize_mix = 0.08;
uniform float ground_ao_height = 0.35;
uniform float ground_ao_strength = 0.26;
uniform float ground_ao_base_y = 0.0;
uniform float saturation_scale = 1.0;
uniform float sharpen_strength = 0.115;
uniform float micro_grain_strength = 0.082;
uniform float micro_grain_scale = 390.0;

varying float v_local_y;

float hd2d_hash(vec2 p) {
	vec3 h = fract(p.xyx * vec3(0.1031, 0.1030, 0.0973));
	h += dot(h, h.yzx + 33.33);
	return fract((h.x + h.y) * h.z);
}

float hd2d_wash(vec2 p) {
	vec2 c = floor(p);
	vec2 t = fract(p);
	t = t * t * (3.0 - 2.0 * t);
	return mix(
		mix(hd2d_hash(c), hd2d_hash(c + vec2(1.0, 0.0)), t.x),
		mix(hd2d_hash(c + vec2(0.0, 1.0)), hd2d_hash(c + vec2(1.0, 1.0)), t.x),
		t.y
	);
}

float bayer4(vec2 px) {
	ivec2 p = ivec2(mod(px, 4.0));
	int m[16] = int[](
		0, 8, 2, 10,
		12, 4, 14, 6,
		3, 11, 1, 9,
		15, 7, 13, 5
	);
	return (float(m[p.y * 4 + p.x]) + 0.5) / 16.0;
}

void vertex() {
	v_local_y = (VERTEX.y - ground_ao_base_y) * max(length(MODEL_MATRIX[1].xyz), 0.001);
}

void fragment() {
	vec2 dx = dFdx(UV);
	vec2 dy = dFdy(UV);

	if (alpha_fade < 0.995 && alpha_fade < bayer4(FRAGCOORD.xy)) {
		discard;
	}

	float res = max(512.0, virtual_texels);
	vec2 footprint = max((abs(dx) + abs(dy)) * res, vec2(0.001));
	vec2 f = fract(UV * res);
	vec2 antialiased = clamp((f - 0.5) / footprint + 0.5, 0.0, 1.0);
	vec2 q = UV + (antialiased - f) * min(0.38, pixel_sharpness) / res;

	vec4 sample_color = textureGrad(albedo_tex, q, dx, dy);
	if (sample_color.a < 0.42) {
		discard;
	}

	vec3 col = sample_color.rgb;
	if (sharpen_strength > 0.001) {
		vec3 soft = textureGrad(albedo_tex, q, dx * 2.4, dy * 2.4).rgb;
		col += clamp(col - soft, vec3(-0.105), vec3(0.115)) * min(0.16, sharpen_strength);
	}

	col *= albedo_tint.rgb;
	float luma = max(0.0001, dot(col, vec3(0.299, 0.587, 0.114)));
	col = mix(vec3(luma), col, clamp(saturation_scale, 0.0, 1.20));
	col *= mix(vec3(1.31, 1.24, 1.16), vec3(1.03, 1.02, 1.0), smoothstep(0.035, 0.72, luma));

	float grain_scale = micro_grain_scale > 1.0 ? min(800.0, micro_grain_scale) : 390.0;
	float grain_weight = 1.0 - smoothstep(0.6, 2.8, max(footprint.x, footprint.y) * grain_scale / res);
	if (grain_weight > 0.001) {
		vec2 grain_uv = UV * vec2(0.34, 1.0) * grain_scale;
		float rub = hd2d_wash(grain_uv + 0.85 * hd2d_wash(grain_uv * 0.18)) - 0.5;
		col *= 1.0 + rub * clamp(micro_grain_strength, 0.055, 0.12) * grain_weight;
	}

	float lv = max(34.0, posterize_levels);
	float quant = floor(sqrt(luma) * lv + 0.5) / lv;
	col *= mix(1.0, clamp(quant * quant / luma, 0.84, 1.16), min(posterize_mix, 0.10));

	float edge = 1.0 - smoothstep(0.05, 0.33, abs(dot(NORMAL, VIEW)));
	col *= 1.0 - edge * min(ink_edge_strength, 0.032);

	if (ground_ao_height > 0.001) {
		float damp = 1.0 - smoothstep(0.0, ground_ao_height, v_local_y);
		col *= 1.0 - damp * ground_ao_strength * vec3(1.04, 0.97, 0.80);
	}

	ALBEDO = clamp(col, vec3(0.0), vec3(1.0));
	if (has_normal_tex) {
		NORMAL_MAP = textureGrad(normal_tex, q, dx, dy).rgb;
		NORMAL_MAP_DEPTH = min(normal_strength, 0.56);
	}
	ROUGHNESS = max(roughness_val, mix(0.73, 0.38, metallic_val));
	METALLIC = metallic_val;
	SPECULAR = min(specular_val, 0.19 + 0.22 * metallic_val);
}
