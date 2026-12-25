shader_type spatial;
render_mode blend_mix, depth_draw_never, cull_back, specular_disabled;

// Standalone HD-2D Single-Layer Stencil-Locked Roof Smooth Fade Shader (Godot 4.5+)
// Solves overlapping multi-eave ghosting during Protocol A architectural occlusion cutaways:
// 1. `stencil_mode read, write, compare_not_equal, 231` ensures each screen pixel blends at most ONE
//    transparent roof layer (outer eave wins; overlapping underside layers never double-darken).
// 2. `depth_draw_never` keeps occluded interior actors & furniture visible while fading smoothly (`roof_alpha`).
// 3. Reconstructs a tangent basis directly from screen-space `dFdx/dFdy` derivatives so normal maps
//    work cleanly even on procedural/untangented meshes, gracefully falling back to face NORMAL on degenerate UVs.
// Note: Requires Godot 4.5+ for `stencil_mode`.

stencil_mode read, write, compare_not_equal, 231;

uniform sampler2D albedo_tex : source_color, hint_default_white, filter_nearest_mipmap;
uniform sampler2D normal_tex : hint_normal, filter_nearest_mipmap, repeat_disable;
uniform bool use_normal_map = false;
uniform float normal_strength : hint_range(0.0, 1.0) = 0.30;
uniform vec4 tint : source_color = vec4(1.0, 1.0, 1.0, 1.0);
uniform vec3 inner_light : source_color = vec3(0.0, 0.0, 0.0);
uniform float roughness_val : hint_range(0.4, 1.0) = 0.94;
uniform float metallic_val : hint_range(0.0, 1.0) = 0.0;
uniform bool uv2_ao_enabled = false;
uniform float uv2_ao_gain : hint_range(0.5, 2.5) = 1.88;

// Drive smoothly from a single occlusion controller (e.g., 1.0 -> 0.22 over 0.24s).
instance uniform float roof_alpha : hint_range(0.0, 1.0) = 1.0;

void fragment() {
	vec4 tex = texture(albedo_tex, UV);
	vec3 base = tex.rgb * tint.rgb;
	if (uv2_ao_enabled) {
		base *= uv2_ao_gain * UV2.x;
	}

	ALBEDO = base;
	ROUGHNESS = roughness_val;
	METALLIC = metallic_val;

	// Reconstruct view-space tangent basis via dFdx/dFdy; preserve face NORMAL on degenerate UVs.
	if (use_normal_map && normal_strength > 0.001) {
		vec2 detail = texture(normal_tex, UV).xy * 2.0 - 1.0;
		vec2 du = dFdx(UV);
		vec2 dv = dFdy(UV);
		vec3 dx = dFdx(VERTEX);
		vec3 dy = dFdy(VERTEX);
		float det = du.x * dv.y - du.y * dv.x;
		float handed = sign(det);
		vec3 t = (dx * dv.y - dy * du.y) * handed;
		t -= NORMAL * dot(t, NORMAL);
		if (abs(det) > 1e-8 && dot(t, t) > 1e-8) {
			t = normalize(t);
			vec3 b = cross(NORMAL, t);
			// Godot normal map green channel points toward negative V.
			b *= sign(dot(b, (dx * dv.x - dy * du.x) * handed));
			vec3 raised = t * detail.x + b * detail.y + NORMAL * sqrt(max(0.0, 1.0 - dot(detail, detail)));
			NORMAL = normalize(mix(NORMAL, raised, normal_strength));
		}
	}

	EMISSION = inner_light * base;
	ALPHA = roof_alpha * tint.a;
}
