shader_type spatial;
render_mode cull_disabled, depth_draw_opaque, specular_disabled;

// Standalone HD-2D 2.5D Stepped-Wind Soft-Edge Foliage Shader (Godot 4.3+)
// 1. Quantizes wind time to stepped sprite-like frames (default 6.5 FPS).
// 2. Snaps horizontal sway toward the world texel grid (~68 px/m) with locked trunk/roots.
// 3. Soft-edge silhouette harmony (`edge_darken_ratio = 0.76`) eliminates white halos and avoids
//    thick 2x black pixel outlines so midground foliage harmonizes with 135 px/m foreground characters.
// 4. Screen-space `fwidth` anti-moiré pre-filtering prevents shimmer at 800x600 / 720p / 1080p.

uniform sampler2D foliage_tex : source_color, filter_linear_mipmap, repeat_disable;
uniform vec4 albedo_tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform float alpha_scissor : hint_range(0.05, 0.95) = 0.72;
uniform float virtual_texels : hint_range(48.0, 512.0) = 168.0;
uniform float anim_fps : hint_range(2.0, 16.0) = 6.5;
uniform float sway_amp : hint_range(0.0, 0.25) = 0.045;
uniform float sway_speed : hint_range(0.2, 6.0) = 2.1;
uniform float sway_start_uv_y : hint_range(0.2, 1.0) = 0.92;
uniform float uv_clip_y_max : hint_range(0.2, 1.0) = 1.0;
uniform bool flip_u = false;
uniform float texel_density = 68.0;
uniform float backlight_strength : hint_range(0.0, 0.8) = 0.20;
uniform float edge_darken_ratio : hint_range(0.25, 1.0) = 0.76;
uniform vec3 edge_harmony_tint : source_color = vec3(0.92, 0.98, 0.90);
uniform bool canopy_sun_gaps = true;

instance uniform float phase_offset = 0.0;
instance uniform vec3 leaf_glaze = vec3(1.0);
instance uniform float alpha_fade : hint_range(0.0, 1.0) = 1.0;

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

float bayer4x4(vec2 screen_px) {
	ivec2 p = ivec2(mod(screen_px, 4.0));
	int idx = p.y * 4 + p.x;
	int m[16] = int[](
		0, 8, 2, 10,
		12, 4, 14, 6,
		3, 11, 1, 9,
		15, 7, 13, 5
	);
	return (float(m[idx]) + 0.5) / 16.0;
}

void vertex() {
	float t = floor(TIME * anim_fps) / max(1.0, anim_fps);
	vec3 world_origin = (MODEL_MATRIX * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
	float phase = world_origin.x * 0.85 + world_origin.z * 0.65 + phase_offset;

	float h_factor = clamp((sway_start_uv_y - UV.y) / max(0.05, sway_start_uv_y), 0.0, 1.0);
	float bend = h_factor * h_factor;

	float wave = sin(t * sway_speed + phase) * 0.75 + cos(t * (sway_speed * 1.65) + phase * 1.3 + UV.x * 2.2) * 0.25;
	float raw_dx = wave * sway_amp * bend;
	float snapped_dx = round(raw_dx * texel_density) / max(1.0, texel_density);

	VERTEX.x += mix(snapped_dx, raw_dx, 0.68);
	VERTEX.z += raw_dx * 0.33;
	NORMAL = normalize(vec3(0.0, 0.72, 0.69));
}

void fragment() {
	vec2 uv = UV;
	if (flip_u) {
		uv.x = 1.0 - uv.x;
	}
	float res = max(1.0, virtual_texels);
	vec2 v_px = uv * res;
	// Compute derivatives before any discard for clean 2x2 quad gradients
	vec2 du = dFdx(uv);
	vec2 dv = dFdy(uv);
	vec2 fw_v = max((abs(du) + abs(dv)) * res, vec2(0.001));
	float fw_max = max(fw_v.x, fw_v.y);

	if (UV.y > uv_clip_y_max) {
		discard;
	}
	if (alpha_fade < 0.99 && alpha_fade < bayer4x4(floor(FRAGCOORD.xy))) {
		discard;
	}

	vec2 q_uv = mix(uv, (floor(v_px) + 0.5) / res, 0.28 * (1.0 - smoothstep(0.38, 1.0, fw_max)));
	vec4 tex = textureGrad(foliage_tex, q_uv, du, dv);
	float cut = mix(alpha_scissor, min(alpha_scissor, 0.50), smoothstep(0.65, 1.45, fw_max));
	if (tex.a < cut) {
		discard;
	}

	vec2 disc = (UV - vec2(0.5, 0.40)) * vec2(2.12, -2.25);
	float clump = hd2d_wash(uv * vec2(8.0, 9.0) + phase_offset);
	float crown = 1.0 - smoothstep(0.5, 0.84, UV.y);
	vec3 dome = normalize(vec3(disc.x * 0.63, 0.60 + disc.y * 0.82 + 0.44 * (clump - 0.5), 0.79));
	vec3 n = normalize(mix(vec3(0.0, 0.46, 0.89), dome, crown));
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);

	float rim = 1.0 - smoothstep(cut, 1.0, tex.a);
	vec3 rgb = tex.rgb * albedo_tint.rgb * COLOR.rgb * leaf_glaze;
	rgb *= mix(vec3(0.69, 0.76, 0.66), vec3(1.32, 1.25, 1.00), smoothstep(-0.60, 0.77, disc.y + 0.45 * clump));
	rgb *= mix(1.0, edge_darken_ratio, rim * 0.42) * mix(vec3(1.0), edge_harmony_tint, rim);

	float gaps = 0.0;
	if (canopy_sun_gaps) {
		float holes = hd2d_wash(UV * vec2(31.0, 37.0) + vec2(phase_offset * 1.8, 0.0));
		gaps = smoothstep(0.71, 0.88, holes + (clump - 0.5) * 0.42) * crown;
	}

	ALBEDO = rgb;
	BACKLIGHT = ALBEDO * backlight_strength;
	ALPHA = tex.a * albedo_tint.a * (1.0 - gaps);
	ALPHA_SCISSOR_THRESHOLD = cut;
	ROUGHNESS = 0.94;
	METALLIC = 0.0;
}
