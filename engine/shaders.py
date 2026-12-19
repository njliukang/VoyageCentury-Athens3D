# GLSL 330 Core Shaders for Native OpenGL 3D Classical Athens Engine

SHADOW_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 2) in vec2 in_uv;

uniform mat4 uLightVP;
uniform mat4 uModel;
out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = uLightVP * uModel * vec4(in_pos, 1.0);
}
"""

SHADOW_INST_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 2) in vec2 in_uv;
layout(location = 4) in mat4 in_inst_model;

uniform mat4 uLightVP;
out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = uLightVP * in_inst_model * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D uAlbedoMap;
uniform float uAlphaCutoff;

void main() {
    if (uAlphaCutoff > 0.01) {
        if (texture(uAlbedoMap, v_uv).a < uAlphaCutoff) discard;
    }
}
"""

PBR_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_col;

uniform mat4 uVP;
uniform mat4 uModel;
uniform mat4 uLightVP;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_vcolor;
out vec4 v_light_pos;
out vec3 v_light_off;

void main() {
    vec4 wp = uModel * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    vec3 wn = normalize(mat3(uModel) * in_norm);
    v_normal = wn;
    v_uv = in_uv;
    v_vcolor = in_col;
    v_light_pos = uLightVP * wp;
    v_light_off = mat3(uLightVP) * wn;
    gl_Position = uVP * wp;
}
"""

PBR_INST_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_col;
layout(location = 4) in mat4 in_inst_model;
layout(location = 8) in vec3 in_inst_tint;

uniform mat4 uVP;
uniform mat4 uLightVP;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_vcolor;
out vec4 v_light_pos;
out vec3 v_light_off;

void main() {
    vec4 wp = in_inst_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    vec3 wn = normalize(mat3(in_inst_model) * in_norm);
    v_normal = wn;
    v_uv = in_uv;
    v_vcolor = in_col * in_inst_tint;
    v_light_pos = uLightVP * wp;
    v_light_off = mat3(uLightVP) * wn;
    gl_Position = uVP * wp;
}
"""

PBR_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_vcolor;
in vec4 v_light_pos;
in vec3 v_light_off;

out vec4 frag_color;

uniform sampler2D uAlbedoMap;
uniform sampler2D uNormalMap;
uniform sampler2D uArmMap;
uniform sampler2D uShadowMap;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uGroundColor;
uniform vec3 uFogColor;
uniform vec3 uSunFogColor;
uniform float uFogDensity;
uniform float uHeightFogDensity;

uniform vec3 uTint;
uniform float uMetallic;
uniform float uRoughnessMul;
uniform float uNormalStrength;
uniform float uAlphaCutoff;
uniform vec3 uEmissive;

uniform int uNumPoints;
uniform vec3 uPointPos[8];
uniform vec3 uPointCol[8];
uniform float uPointRadius[8];

const float PI = 3.14159265359;

// Cotangent-frame derivative tangent-space normal perturbation
vec3 perturbNormal(vec3 N, vec3 pos, vec2 uv, vec3 mapN) {
    vec3 dp1 = dFdx(pos);
    vec3 dp2 = dFdy(pos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);

    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    mat3 TBN = mat3(T * invmax, B * invmax, N);
    mapN.xy *= uNormalStrength;
    return normalize(TBN * normalize(mapN));
}

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / (PI * denom * denom + 1e-6);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k + 1e-6);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float calcShadow(vec4 lightPos, vec3 lightOff, vec3 geomN, vec3 L) {
    float ndl = max(dot(geomN, L), 0.0);
    float normalOff = mix(0.28, 0.08, ndl);
    vec4 lightSpacePos = lightPos + vec4(lightOff * normalOff, 0.0);
    vec3 proj = lightSpacePos.xyz / lightSpacePos.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) return 1.0;

    float bias = max(0.00032 * (1.0 - ndl), 0.00010);
    vec2 texelSize = 1.0 / vec2(textureSize(uShadowMap, 0));

    // Fast 4-tap Vogel disk PCF with per-fragment rotation (4x faster shadow reads)
    float seed = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 6.283185;
    float cs = cos(seed), sn = sin(seed);
    float shadow = 0.0;
    const float goldenAngle = 2.3999632;
    for (int i = 0; i < 4; i++) {
        float r = sqrt((float(i) + 0.5) / 4.0) * 1.55;
        float theta = float(i) * goldenAngle;
        vec2 off = vec2(cos(theta), sin(theta)) * r;
        vec2 rot = vec2(off.x * cs - off.y * sn, off.x * sn + off.y * cs);
        float d = texture(uShadowMap, proj.xy + rot * texelSize).r;
        shadow += (proj.z - bias) <= d ? 1.0 : 0.0;
    }
    return shadow * 0.25;
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise2(vec2 x) {
    vec2 i = floor(x);
    vec2 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

void main() {
    vec4 texAlbedo = texture(uAlbedoMap, v_uv);
    if (uAlphaCutoff > 0.01 && texAlbedo.a < uAlphaCutoff) discard;

    vec3 albedo = texAlbedo.rgb * uTint * v_vcolor;
    vec3 arm = texture(uArmMap, v_uv).rgb;
    float texAO = arm.r;
    float roughness = clamp(arm.g * uRoughnessMul, 0.08, 0.98);
    float metallic = clamp(uMetallic, 0.0, 1.0);

    vec3 camVec = uCamPos - v_world_pos;
    float camDist = length(camVec);
    vec3 V = camVec / max(camDist, 0.001);

    vec3 geomN = normalize(v_normal);
    if (!gl_FrontFacing) geomN = -geomN;
    vec3 N = geomN;
    if (uNormalStrength > 0.01 && camDist < 170.0) {
        vec3 mapN = texture(uNormalMap, v_uv).xyz * 2.0 - 1.0;
        N = perturbNormal(geomN, v_world_pos, v_uv, mapN);
    }

    // Lightweight distance-culled Mediterranean weathering & canopy variation
    if (camDist < 240.0) {
        if (uAlphaCutoff <= 0.01 && metallic < 0.5 && dot(uEmissive, uEmissive) < 0.01) {
            float nMacro = vnoise2(v_world_pos.xz * 0.16 + v_world_pos.y * 0.11);
            float patina = mix(0.88, 1.08, nMacro);
            albedo *= patina;
            roughness = clamp(roughness + (nMacro - 0.5) * 0.14, 0.08, 0.98);
        } else if (uAlphaCutoff > 0.01) {
            float canopyVar = vnoise2(v_world_pos.xz * 0.28 + v_world_pos.y * 0.19);
            albedo *= mix(0.85, 1.14, canopyVar);
        }
    }

    vec3 L = normalize(uSunDir);
    vec3 H = normalize(V + L);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // Direct Sun PBR
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0), 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);

    // Foliage back-translucency + skip shadow PCF when facing away from sun or beyond shadow frustum!
    float wrap = uAlphaCutoff > 0.01 ? max(0.0, dot(-N, L)) * 0.35 : 0.0;
    float shadow = (NdotL > 0.001 && camDist < 540.0) ? calcShadow(v_light_pos, v_light_off, geomN, L) : 0.0;
    vec3 Lo = (kD * albedo / PI + spec) * uSunColor * (NdotL * shadow + wrap * 0.45);

    // Dynamic Point Lights (skip loop outside 240m range!)
    if (camDist < 240.0) {
        for (int i = 0; i < 8; i++) {
            if (i >= uNumPoints) break;
            vec3 pVec = uPointPos[i] - v_world_pos;
            float dist = length(pVec);
            float rad = uPointRadius[i];
            if (dist < rad) {
                vec3 pL = pVec / max(dist, 0.001);
                vec3 pH = normalize(V + pL);
                float att = pow(clamp(1.0 - dist / rad, 0.0, 1.0), 2.0);
                float pNdotL = max(dot(N, pL), 0.0);
                float pSpec = DistributionGGX(N, pH, roughness) * 0.35;
                Lo += (albedo / PI + pSpec * F0) * uPointCol[i] * pNdotL * att;
            }
        }
    }

    // Hemisphere Sky & Limestone Bounce Ambient
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyBounce = mix(uGroundColor, uSkyColor, hemi);
    float ndotv = max(dot(N, V), 0.0);
    vec3 kS_amb = fresnelSchlick(ndotv, F0);
    vec3 ambSpec = skyBounce * kS_amb * (1.0 - roughness) * 0.75;
    vec3 ambient = ((1.0 - metallic) * albedo * skyBounce * 0.38 + ambSpec) * texAO;

    // Subtle cinematic rim light for sculptural Black-Myth/Skyrim silhouette pop
    float rim = pow(1.0 - ndotv, 4.0) * max(dot(-V, L) * 0.5 + 0.5, 0.15);
    ambient += uSunColor * rim * 0.06 * (1.0 - roughness * 0.5);

    vec3 color = ambient + Lo + uEmissive;

    // Skyrim-style Layered Aerial Perspective + Coastal Valley Mist
    vec3 camRay = v_world_pos - uCamPos;
    float dist = length(camRay);
    vec3 viewDir = camRay / max(dist, 0.001);
    float distFog = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
    float heightFactor = exp(-max(0.0, v_world_pos.y - 1.5) * uHeightFogDensity);
    float coastalMist = (1.0 - exp(-dist * 0.0018)) * heightFactor * 0.24;
    float totalFog = clamp(max(distFog, coastalMist), 0.0, 0.94);

    float sunAlign = pow(max(dot(viewDir, L), 0.0), 5.0);
    vec3 fogCol = mix(uFogColor, uSunFogColor, sunAlign * 0.72);
    color = mix(color, fogCol, totalFog);

    frag_color = vec4(color, 1.0);
}
"""

COPY_DEPTH_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D uDepthTex;
void main() {
    float d = texture(uDepthTex, v_uv).r;
    frag_color = vec4(d, 0.0, 0.0, 1.0);
}
"""

WATER_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;

uniform mat4 uVP;
uniform mat4 uModel;
uniform float uTime;

out vec3 v_world_pos;
out vec3 v_normal;
out float v_crest;
out float v_whitecap;
out float v_shore_calm;

vec3 gerstner(vec2 p, vec2 dir, float steep, float wl, float spd, float t,
              inout vec3 tangent, inout vec3 binorm, inout mat2 jac) {
    float k = 6.283185 / wl;
    float c = sqrt(9.8 / k) * spd;
    vec2 d = normalize(dir);
    float f = k * (dot(d, p) - c * t);
    float a = steep / k;
    float sf = sin(f);
    float cf = cos(f);
    tangent += vec3(-d.x * d.x * (steep * sf), d.x * (steep * cf), -d.x * d.y * (steep * sf));
    binorm  += vec3(-d.x * d.y * (steep * sf), d.y * (steep * cf), -d.y * d.y * (steep * sf));
    jac[0][0] -= d.x * d.x * (steep * sf);
    jac[1][1] -= d.y * d.y * (steep * sf);
    jac[0][1] -= d.x * d.y * (steep * sf);
    jac[1][0] -= d.x * d.y * (steep * sf);
    return vec3(d.x * (a * cf), a * sf, d.y * (a * cf));
}

void main() {
    vec4 wp = uModel * vec4(in_pos, 1.0);
    vec3 p = wp.xyz;
    vec3 t = vec3(1.0, 0.0, 0.0);
    vec3 b = vec3(0.0, 0.0, 1.0);
    mat2 jac = mat2(1.0);

    // 4 cohesive non-orthogonal Aegean swells so the ocean breathes as one unified water body
    float fineMeshMask = smoothstep(340.0, 210.0, wp.z) * smoothstep(240.0, 170.0, abs(wp.x));
    vec3 disp = vec3(0.0);
    disp += gerstner(p.xz, vec2( 0.87, -0.49), 0.060, 56.0, 0.58, uTime, t, b, jac);
    disp += gerstner(p.xz, vec2(-0.52, -0.85), 0.048, 34.0, 0.68, uTime, t, b, jac);
    disp += gerstner(p.xz, vec2( 0.29, -0.96), 0.036 * mix(0.45, 1.0, fineMeshMask), 21.0, 0.80, uTime, t, b, jac);
    disp += gerstner(p.xz, vec2(-0.84, -0.54), 0.025 * fineMeshMask, 14.5, 0.92, uTime, t, b, jac);

    float shoreCalm = smoothstep(104.0, 185.0, wp.z) * 0.76 + 0.24;
    if (abs(wp.x) > 170.0) {
        shoreCalm = max(shoreCalm, smoothstep(82.0, 150.0, wp.z) * 0.72 + 0.26);
    }
    wp.xyz += disp * shoreCalm;

    v_world_pos = wp.xyz;
    vec3 n_raw = cross(b, t);
    v_normal = normalize(mix(vec3(0.0, 1.0, 0.0), normalize(n_raw), min(1.0, shoreCalm * 1.12)));
    v_crest = clamp(disp.y * 1.75 * shoreCalm + 0.34, 0.0, 1.0);
    float jDet = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    v_whitecap = clamp(smoothstep(0.76, 0.38, jDet) * smoothstep(0.32, 0.75, shoreCalm), 0.0, 1.0);
    v_shore_calm = shoreCalm;
    gl_Position = uVP * wp;
}
"""

WATER_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in float v_crest;
in float v_whitecap;
in float v_shore_calm;

out vec4 frag_color;

uniform sampler2D uSceneDepthTex;
uniform sampler2D uOceanTex;
uniform mat4 uInvVP;
uniform vec2 uResolution;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform vec3 uSunFogColor;
uniform float uTime;
uniform float uFogDensity;

void main() {
    vec2 wp = v_world_pos.xz;
    vec3 camRay = v_world_pos - uCamPos;
    float dist = length(camRay);
    vec3 viewDir = camRay / max(dist, 0.001);

    // Scene depth reconstruction for coastline/hull/rock collision & refraction color
    vec2 screenUV = clamp(gl_FragCoord.xy / max(uResolution, vec2(1.0)), 0.0, 1.0);
    float rawD = texture(uSceneDepthTex, screenUV).r;
    float waterDepth = 18.0;
    float rayDepth = 80.0;
    vec3 sceneWP = v_world_pos - vec3(0.0, 18.0, 0.0);
    if (rawD < 0.99992) {
        vec4 clipPos = vec4(screenUV * 2.0 - 1.0, rawD * 2.0 - 1.0, 1.0);
        vec4 sp = uInvVP * clipPos;
        sp.xyz /= max(sp.w, 1e-5);
        sceneWP = sp.xyz;
        waterDepth = max(0.0, v_world_pos.y - sceneWP.y);
        rayDepth = max(0.0, length(sceneWP - v_world_pos));
    }

    // 3 non-harmonic rotated Phillips 2D-FFT ocean fetches -> cohesive, natural sea with ZERO grid/plaid artifacts!
    const mat2 R2 = mat2( 0.7986, -0.6018,  0.6018, 0.7986); // +37 deg
    const mat2 R3 = mat2( 0.6018,  0.7986, -0.7986, 0.6018); // -53 deg
    vec4 s1 = texture(uOceanTex, wp * 0.017 + vec2(uTime * 0.018, -uTime * 0.012));
    vec4 s2 = texture(uOceanTex, (R2 * wp) * 0.047 + vec2(-uTime * 0.027, -uTime * 0.019));
    vec4 s3 = texture(uOceanTex, (R3 * wp) * 0.135 + vec2( uTime * 0.039,  uTime * 0.029));

    vec2 g1 = s1.rg * 2.0 - 1.0;
    vec2 g2 = transpose(R2) * (s2.rg * 2.0 - 1.0);
    vec2 g3 = transpose(R3) * (s3.rg * 2.0 - 1.0);
    float nearFade = exp(-dist * 0.008);
    vec2 grad = g1 * 0.54 + g2 * 0.34 + g3 * (0.20 * nearFade);

    float impactZone = 1.0 - smoothstep(0.4, 3.8, rayDepth);
    float rippleStrength = exp(-dist * 0.0022) * (0.48 + 0.24 * impactZone);
    vec3 N = normalize(v_normal + vec3(-grad.x * rippleStrength, 0.0, -grad.y * rippleStrength));

    vec3 V = -viewDir;
    vec3 L = normalize(uSunDir);

    // Physical Beer-Lambert optical water depth color absorption
    float fftWaveH = s1.b * 0.58 + s2.b * 0.42;
    vec3 shallowCol = vec3(0.024, 0.155, 0.200);
    vec3 midCol     = vec3(0.014, 0.105, 0.182);
    vec3 deepCol    = vec3(0.007, 0.034, 0.092);
    float optDepth  = max(0.0, waterDepth * 1.85 + (fftWaveH - 0.5) * 0.35);
    vec3 absorb = exp(-optDepth * vec3(2.6, 1.05, 0.50));
    vec3 waterCol = mix(deepCol, midCol, clamp(absorb.g * 0.85 + v_crest * 0.20, 0.0, 1.0));
    waterCol = mix(waterCol, shallowCol, clamp(absorb.r * 0.72, 0.0, 1.0));

    // Sunlit shallow coastal caustics
    if (waterDepth < 3.0 && rawD < 0.99992) {
        float cFade = (1.0 - smoothstep(0.7, 3.0, waterDepth)) * exp(-dist * 0.006);
        float caus = s2.a * s3.a;
        waterCol += uSunColor * vec3(0.14, 0.26, 0.24) * caus * clamp(absorb.r, 0.0, 1.0) * cFade;
    }

    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.025 + 0.975 * pow(1.0 - ndotv, 5.0);

    // Sky reflection + emerald subsurface crest scattering
    vec3 R = reflect(-V, N);
    float skyGrad = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 skyRefl = mix(uFogColor * 1.02, uSkyColor * 0.94, skyGrad);
    float sss = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 3.2) * (v_crest * 0.80 + fftWaveH * 0.30);
    waterCol += vec3(0.04, 0.25, 0.24) * sss * 0.45;
    waterCol = mix(waterCol, skyRefl, fresnel * 0.68);

    // Crisp sparkling microfacet sun glints
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float specSharp = pow(NdotH, 480.0) * (2.1 + 1.4 * smoothstep(0.50, 0.88, s2.b));
    float specMid   = pow(NdotH, 96.0) * 0.32;
    float specSoft  = pow(NdotH, 18.0) * 0.04;
    waterCol += uSunColor * (specSharp + specMid + specSoft);

    // Organic pre-baked Voronoi honeycomb bubble foam & slope-aware surf
    float bubbleLace = clamp(s2.a * 0.65 + s3.a * 0.55, 0.0, 1.0);
    float wispMask   = smoothstep(0.32, 0.78, fftWaveH);

    float depthSlope = length(vec2(dFdx(waterDepth), dFdy(waterDepth)));
    float beachSlopeMask = 1.0 - smoothstep(0.04, 0.16, depthSlope);

    float wDepth = max(0.0, waterDepth + (s1.b - 0.5) * 0.45 + (s2.b - 0.5) * 0.22);
    float crashPulse = 0.50 + 0.50 * sin(uTime * 2.55 - wDepth * 3.0 + fftWaveH * 5.2);
    float impactBand = pow(clamp(1.0 - wDepth / 0.42, 0.0, 1.0), 1.65) * (0.14 + 0.86 * bubbleLace) * (0.50 + 0.50 * crashPulse);
    float eddyWeb    = pow(clamp(1.0 - wDepth / 0.82, 0.0, 1.0), 2.10) * bubbleLace * wispMask * 0.62;

    float shallowMask = smoothstep(0.04, 0.20, waterDepth) * (1.0 - smoothstep(0.55, 1.75, waterDepth)) * beachSlopeMask;
    float rollerWave  = 0.5 + 0.5 * sin(wDepth * 5.5 - uTime * 2.65 + s1.b * 4.2);
    float rollerFoam  = shallowMask * pow(rollerWave, 4.0) * (0.18 + 0.82 * bubbleLace) * 0.82;

    // Natural open-sea whitecaps driven by smooth FFT crest spectrum (zero lattice dot-matrix!)
    float crestWhitecap = smoothstep(0.68, 0.94, fftWaveH * 0.78 + v_whitecap * 0.38) * smoothstep(0.30, 0.75, v_shore_calm);
    float openFoam = crestWhitecap * (0.28 + 0.72 * bubbleLace) * 0.68;

    float foam = clamp(impactBand + eddyWeb + rollerFoam + openFoam, 0.0, 0.94);
    foam *= exp(-dist * 0.0017);

    float sunLit = 0.68 + 0.32 * max(dot(N, L), 0.0);
    vec3 foamCol = mix(uSkyColor * 0.95, vec3(0.96, 0.99, 1.0) * sunLit, 0.82);
    waterCol = mix(waterCol, foamCol, foam * 0.92);

    // Atmospheric horizon blending
    float fog = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
    float sunAlign = pow(max(dot(viewDir, L), 0.0), 5.0);
    vec3 fogCol = mix(uFogColor, uSunFogColor, sunAlign * 0.72);
    waterCol = mix(waterCol, fogCol, clamp(fog, 0.0, 0.96));

    // Clean organic shoreline feathering, fading smoothly to 99.5% opaque deep water
    float shoreAlpha = smoothstep(0.0, 0.16, rayDepth) * mix(0.84, 0.995, clamp(waterDepth * 1.35, 0.0, 1.0));
    float alpha = clamp(shoreAlpha + foam * 0.62, 0.0, 1.0);
    frag_color = vec4(waterCol, alpha);
}
"""

SKY_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;

uniform mat4 uVP_NoTrans;
out vec3 v_dir;

void main() {
    v_dir = in_pos;
    vec4 pos = uVP_NoTrans * vec4(in_pos, 1.0);
    gl_Position = pos.xyww;
}
"""

SKY_FRAG = """
#version 330 core
in vec3 v_dir;
out vec4 frag_color;

uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uZenithColor;
uniform vec3 uHorizonColor;
uniform vec3 uSunHorizonColor;
uniform float uTime;

// Ashima 2D C2 Simplex Noise (equilateral triangle lattice, zero sin() hash, zero grid squares)
vec3 mod289_3(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec2 mod289_2(vec2 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 permute_3(vec3 x) { return mod289_3(((x * 34.0) + 1.0) * x); }

float snoise(vec2 v) {
    const vec4 C = vec4(
        0.211324865405187,   // (3.0 - sqrt(3.0)) / 6.0
        0.366025403784439,   // 0.5 * (sqrt(3.0) - 1.0)
       -0.577350269189626,   // -1.0 + 2.0 * C.x
        0.024390243902439    // 1.0 / 41.0
    );
    vec2 i  = floor(v + dot(v, C.yy));
    vec2 x0 = v - i + dot(i, C.xx);
    vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    vec4 x12 = x0.xyxy + C.xxzz;
    x12.xy -= i1;
    i = mod289_2(i);
    vec3 p = permute_3(permute_3(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
    vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x12.xy, x12.xy), dot(x12.zw, x12.zw)), 0.0);
    m = m * m;
    m = m * m;
    vec3 x = 2.0 * fract(p * C.www) - 1.0;
    vec3 h = abs(x) - 0.5;
    vec3 ox = floor(x + 0.5);
    vec3 a0 = x - ox;
    m *= 1.79284291400159 - 0.85373472095314 * (a0 * a0 + h * h);
    vec3 g;
    g.x = a0.x * x0.x + h.x * x0.y;
    g.yz = a0.yz * x12.xz + h.yz * x12.yw;
    return 0.5 + 0.5 * (130.0 * dot(m, g));
}

float cloudFbm(vec2 p, int octaves) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.866, -0.500, 0.500, 0.866);
    for (int i = 0; i < octaves; i++) {
        v += a * snoise(p);
        p = rot * (p * 2.03) + vec2(17.3, 9.7);
        a *= 0.50;
    }
    return clamp(v, 0.0, 1.0);
}

void main() {
    vec3 d = normalize(v_dir);
    vec3 L = normalize(uSunDir);

    float elev = clamp(d.y, 0.0, 1.0);
    float sunAlign = max(dot(d, L), 0.0);

    vec3 horCol = mix(uHorizonColor, uSunHorizonColor, pow(sunAlign, 2.6) * 0.85);
    vec3 sky = mix(horCol, uZenithColor, pow(elev, 0.56));

    // Mie solar aureole & luminous sun disk
    sky += uSunColor * pow(sunAlign, 18.0) * 0.45;
    float sunDisk = smoothstep(0.99935, 0.99985, sunAlign);
    sky += uSunColor * sunDisk * 9.5;

    // Organic domain-warped Simplex volumetric cumulus clouds + high wispy cirrus veil
    if (d.y > 0.015) {
        vec2 uv = d.xz / (d.y + 0.16) * 0.92 + vec2(uTime * 0.0045, uTime * 0.0020);
        vec2 warp = vec2(
            cloudFbm(uv * 0.72 + vec2(1.7, 9.2), 2),
            cloudFbm(uv * 0.72 + vec2(8.3, 2.8), 2)
        );
        float cMain = cloudFbm(uv * 1.15 + (warp - 0.5) * 0.65, 5);
        float cDetail = cloudFbm(uv * 2.65 - warp * 0.35 + vec2(uTime * 0.003, 0.0), 3);
        float cumulus = clamp(cMain * 0.80 + cDetail * 0.20, 0.0, 1.0);

        float cloudDensity = smoothstep(0.47, 0.78, cumulus);

        // Directional self-shadowing toward sun for sculpted 3D silver-lined cloud tops
        vec2 sunStep = normalize(L.xz + vec2(1e-4, 0.0)) * 0.14;
        float cLitSample = cloudFbm((uv + sunStep) * 1.15 + (warp - 0.5) * 0.65, 3);
        float trans = clamp(exp(-(cLitSample - cMain) * 3.8), 0.22, 1.0);

        // Delicate upper-atmosphere cirrus wisps
        float cirrus = smoothstep(0.56, 0.88, cloudFbm(uv * vec2(1.8, 3.6) + warp * 0.4, 3)) * 0.32;

        float horizonFade = smoothstep(0.015, 0.24, d.y);
        float alpha = clamp((cloudDensity * 0.88 + cirrus * (1.0 - cloudDensity)) * horizonFade, 0.0, 0.94);

        vec3 ambShadow = mix(uHorizonColor * 0.75 + vec3(0.18, 0.22, 0.32), uZenithColor * 0.55 + vec3(0.32, 0.36, 0.46), 0.5);
        vec3 sunLitCol = uSunColor * 0.92 + vec3(0.34, 0.32, 0.28);
        vec3 cloudCol = mix(ambShadow, sunLitCol, smoothstep(0.24, 0.86, trans * (0.45 + 0.55 * cumulus)));
        cloudCol += uSunColor * pow(sunAlign, 5.5) * (1.0 - cloudDensity * 0.45) * 0.58;
        cloudCol = mix(cloudCol, horCol, (1.0 - horizonFade) * 0.55);

        sky = mix(sky, cloudCol, alpha);
    }

    frag_color = vec4(sky, 1.0);
}
"""

FULLSCREEN_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

POST_SSAO_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D uDepthTex;
uniform mat4 uInvProj;
uniform mat4 uProj;
uniform vec2 uResolution;

vec3 viewPosFromDepth(vec2 uv) {
    float z = texture(uDepthTex, uv).r * 2.0 - 1.0;
    vec4 clip = vec4(uv * 2.0 - 1.0, z, 1.0);
    vec4 vp = uInvProj * clip;
    return vp.xyz / vp.w;
}

float hash12(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    float rawD = texture(uDepthTex, v_uv).r;
    if (rawD >= 0.9999) {
        frag_color = vec4(1.0);
        return;
    }

    vec3 P = viewPosFromDepth(v_uv);
    vec3 dPdx = dFdx(P);
    vec3 dPdy = dFdy(P);
    vec3 N = normalize(cross(dPdx, dPdy));

    float radius = clamp(-P.z * 0.045, 0.85, 4.2);
    float occ = 0.0;
    float rot = hash12(gl_FragCoord.xy) * 6.283185;
    float cs = cos(rot), sn = sin(rot);

    for (int i = 0; i < 8; i++) {
        float fi = float(i);
        float ang = fi * 2.399963 + rot;
        float r = sqrt((fi + 0.5) / 8.0) * radius;
        vec3 offset = vec3(cos(ang) * r, sin(ang) * r, -((fi + 1.0) / 8.0) * radius * 0.45);
        // Orient roughly into surface hemisphere
        if (dot(offset, N) < 0.0) offset = -offset;
        vec3 samp = P + offset;
        vec4 proj = uProj * vec4(samp, 1.0);
        vec2 suv = proj.xy / proj.w * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;

        float sampDepth = viewPosFromDepth(suv).z;
        float rangeCheck = smoothstep(0.0, 1.0, radius / (abs(P.z - sampDepth) + 0.001));
        occ += (sampDepth >= samp.z + 0.06 ? 1.0 : 0.0) * rangeCheck;
    }

    float ao = 1.0 - (occ / 8.0) * 0.72;
    frag_color = vec4(vec3(clamp(ao, 0.28, 1.0)), 1.0);
}
"""

POST_GODRAYS_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D uDepthTex;
uniform sampler2D uHdrTex;
uniform vec2 uSunScreenPos;
uniform float uSunVisible;
uniform vec3 uSunColor;

void main() {
    if (uSunVisible <= 0.01) {
        frag_color = vec4(0.0);
        return;
    }

    vec2 delta = (v_uv - uSunScreenPos) * (1.0 / 18.0) * 0.85;
    vec2 uv = v_uv;
    float illum = 1.0;
    vec3 shafts = vec3(0.0);

    for (int i = 0; i < 18; i++) {
        uv -= delta;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) continue;
        float d = texture(uDepthTex, uv).r;
        // Sky pixels (depth ~ 1.0) emit sun scatter occluded by foreground Acropolis & Parthenon silhouettes
        float isSky = step(0.9994, d);
        vec3 s = texture(uHdrTex, uv).rgb * isSky;
        shafts += s * illum * 0.056;
        illum *= 0.945;
    }

    float radial = exp(-length(v_uv - uSunScreenPos) * 1.45);
    frag_color = vec4(shafts * uSunColor * radial * uSunVisible * 0.24, 1.0);
}
"""

POST_BRIGHT_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D uTex;
uniform float uThreshold;

void main() {
    vec3 c = texture(uTex, v_uv).rgb;
    float br = max(max(c.r, c.g), c.b);
    float contrib = max(0.0, br - uThreshold) / max(br, 0.0001);
    frag_color = vec4(c * contrib, 1.0);
}
"""

POST_BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D uTex;
uniform vec2 uTexelOffset;

void main() {
    const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 res = texture(uTex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 off = uTexelOffset * float(i);
        res += texture(uTex, v_uv + off).rgb * w[i];
        res += texture(uTex, v_uv - off).rgb * w[i];
    }
    frag_color = vec4(res, 1.0);
}
"""

POST_FINAL_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D uHdrTex;
uniform sampler2D uSsaoTex;
uniform sampler2D uGodRayTex;
uniform sampler2D uBloomTex;
uniform float uExposure;
uniform float uSsaoStrength;

vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 px = 1.0 / vec2(textureSize(uHdrTex, 0));
    // Light FXAA-style 5-tap edge smoothing
    vec3 cM = texture(uHdrTex, v_uv).rgb;
    vec3 cNW = texture(uHdrTex, v_uv + vec2(-px.x, -px.y) * 0.5).rgb;
    vec3 cNE = texture(uHdrTex, v_uv + vec2( px.x, -px.y) * 0.5).rgb;
    vec3 cSW = texture(uHdrTex, v_uv + vec2(-px.x,  px.y) * 0.5).rgb;
    vec3 cSE = texture(uHdrTex, v_uv + vec2( px.x,  px.y) * 0.5).rgb;
    float lM = dot(cM, vec3(0.299, 0.587, 0.114));
    float lMin = min(lM, min(min(dot(cNW, vec3(0.299,0.587,0.114)), dot(cNE, vec3(0.299,0.587,0.114))),
                             min(dot(cSW, vec3(0.299,0.587,0.114)), dot(cSE, vec3(0.299,0.587,0.114)))));
    float lMax = max(lM, max(max(dot(cNW, vec3(0.299,0.587,0.114)), dot(cNE, vec3(0.299,0.587,0.114))),
                             max(dot(cSW, vec3(0.299,0.587,0.114)), dot(cSE, vec3(0.299,0.587,0.114)))));
    vec3 hdr = (lMax - lMin > 0.18) ? (cM * 0.4 + (cNW + cNE + cSW + cSE) * 0.15) : cM;

    float ao = mix(1.0, texture(uSsaoTex, v_uv).r, uSsaoStrength);
    vec3 shafts = texture(uGodRayTex, v_uv).rgb;
    vec3 bloom = texture(uBloomTex, v_uv).rgb;

    vec3 col = hdr * ao + shafts + bloom * 0.28;
    col = acesFilmic(col * uExposure);

    // Skyrim / Black-Myth cinematic color grading: warm golden highlights, cool deep shadows
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(lum), col, 1.15);
    vec3 shadowCol = vec3(0.94, 0.98, 1.06);
    vec3 highCol = vec3(1.05, 1.01, 0.94);
    col *= mix(shadowCol, highCol, smoothstep(0.15, 0.85, lum));

    // Subtle filmic vignette
    vec2 cen = v_uv - 0.5;
    col *= clamp(1.0 - dot(cen, cen) * 0.34, 0.68, 1.0);

    // Gamma 2.2 sRGB output
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    frag_color = vec4(col, 1.0);
}
"""

SPLASH_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec3 in_origin;
layout(location = 2) in vec3 in_normal;
layout(location = 3) in vec4 in_params; // phase, period, h_scale, w_scale

uniform mat4 uVP;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform float uTime;

out vec2 v_uv;
out float v_life;
out float v_alpha;
out float v_seed;
out vec3 v_world_pos;

void main() {
    float phase = in_params.x;
    float period = max(in_params.y, 0.9);
    float h_sc = in_params.z;
    float w_sc = in_params.w;

    float d_cam = length(in_origin - uCamPos);
    if (d_cam > 480.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_alpha = 0.0;
        v_uv = vec2(0.5);
        v_life = 0.0;
        v_seed = 0.0;
        v_world_pos = in_origin;
        return;
    }

    float u = fract(uTime / period + phase);
    float burstFade = smoothstep(0.0, 0.09, u) * (1.0 - smoothstep(0.68, 1.0, u));
    float t_arc = clamp(u / 0.90, 0.0, 1.0);

    // Ballistic wave crash trajectory: upward burst + outward spray scatter along obstacle normal
    float rise = 4.0 * t_arc * (1.0 - t_arc * 0.80) * h_sc;
    float out_throw = pow(t_arc, 0.72) * w_sc * 0.46;
    vec3 n_out = normalize(in_normal + vec3(0.0, 0.001, 0.0));
    vec3 center = in_origin + vec3(0.0, rise, 0.0) + n_out * out_throw;

    float cur_w = w_sc * mix(0.55, 1.38, pow(t_arc, 0.65));
    float cur_h = max(0.8, h_sc * 1.15) * mix(0.45, 1.28, pow(t_arc, 0.55));
    vec3 cam_up_tilt = normalize(mix(uCamUp, vec3(0.0, 1.0, 0.0), 0.55));
    vec3 wp = center + uCamRight * (in_pos.x * cur_w) + cam_up_tilt * (in_pos.y * cur_h);

    v_uv = in_pos + vec2(0.5);
    v_life = t_arc;
    v_alpha = burstFade * exp(-d_cam * 0.0022);
    v_seed = phase * 37.3 + dot(in_origin.xz, vec2(0.17, 0.31));
    v_world_pos = wp;
    gl_Position = uVP * vec4(wp, 1.0);
}
"""

SPLASH_FRAG = """
#version 330 core
in vec2 v_uv;
in float v_life;
in float v_alpha;
in float v_seed;
in vec3 v_world_pos;

out vec4 frag_color;

uniform sampler2D uSceneDepthTex;
uniform vec2 uResolution;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform vec3 uSunFogColor;
uniform float uFogDensity;
uniform float uTime;

float spHash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float spNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(spHash(i), spHash(i + vec2(1.0, 0.0)), u.x),
        mix(spHash(i + vec2(0.0, 1.0)), spHash(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

void main() {
    if (v_alpha < 0.02) discard;

    // Zero quad borders: strict radial boundary fade before square edge
    float edgeDist = length(v_uv - vec2(0.5));
    float quadMask = smoothstep(0.49, 0.16, edgeDist);
    if (quadMask < 0.01) discard;

    // Crisp sparkling white sea-spray froth + flying fine water droplets (NO grey smoke squares!)
    float nMacro = spNoise(vec2(v_uv.x * 5.0 + v_seed, v_uv.y * 4.2 - uTime * 2.4));
    float nFroth = spNoise(vec2(v_uv.x * 11.5 - v_seed * 0.7, v_uv.y * 9.5 - uTime * 3.8));
    float nDrops = spNoise(vec2(v_uv.x * 28.0 + v_seed * 1.9, v_uv.y * 26.0 - uTime * 5.4));
    float nFine  = spNoise(vec2(v_uv.x * 46.0 - v_seed * 2.3, v_uv.y * 42.0 - uTime * 6.5));

    vec2 p = (v_uv - vec2(0.5, 0.36)) * vec2(2.1, 2.2) + vec2((nMacro - 0.5) * 0.55, (nFroth - 0.5) * 0.45);
    float shapeMask = smoothstep(1.0, 0.20, length(p));

    // Wet surging white foam apron near water + dissolving flying droplets toward crest
    float threshold = mix(0.32, 0.68, v_life);
    float frothy = smoothstep(threshold, threshold + 0.30, nMacro * 0.45 + nFroth * 0.55);
    float drops  = pow(smoothstep(0.52, 0.84, nDrops * 0.55 + nFine * 0.45), 1.35) * smoothstep(0.12, 0.70, v_uv.y);
    float density = clamp(shapeMask * quadMask * (frothy * 0.92 + drops * 1.15), 0.0, 1.0);

    // Depth fade against opaque geometry so spray plumes hug rocks/seawalls/hulls smoothly
    vec2 suv = clamp(gl_FragCoord.xy / max(uResolution, vec2(1.0)), 0.0, 1.0);
    float sceneD = texture(uSceneDepthTex, suv).r;
    float depthDiff = max(0.0, sceneD - gl_FragCoord.z);
    float softClip = clamp(depthDiff * 700.0 + 0.08, 0.0, 1.0);

    float alpha = density * v_alpha * softClip * mix(0.88, 0.38, v_life);
    if (alpha < 0.03) discard;

    vec3 camRay = v_world_pos - uCamPos;
    float dist = length(camRay);
    vec3 viewDir = camRay / max(dist, 0.001);
    vec3 L = normalize(uSunDir);

    // Clean sunlit white sea spray with subtle sky bounce
    float backLit = pow(max(dot(viewDir, L), 0.0), 4.0);
    vec3 skyFill = uSkyColor * 0.25 + vec3(0.72, 0.78, 0.82);
    vec3 col = mix(skyFill, vec3(0.98, 0.99, 1.0) * (uSunColor * 0.22 + vec3(0.84)), 0.80);
    col += uSunColor * backLit * 0.34;

    float fog = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
    vec3 fogCol = mix(uFogColor, uSunFogColor, pow(max(dot(viewDir, L), 0.0), 5.0) * 0.72);
    col = mix(col, fogCol, clamp(fog, 0.0, 0.96));
    frag_color = vec4(col, alpha);
}
"""

FIRE_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;   // x:[-0.5..0.5], y:[0.0..1.0]
layout(location = 1) in vec3 in_origin;
layout(location = 2) in vec4 in_params; // width, height, phase, angle_rad (<0 => billboard)

uniform mat4 uVP;
uniform vec3 uCamRight;
uniform float uTime;

out vec2 v_uv;
out float v_seed;
out float v_is_smoke;
out vec3 v_world_pos;

void main() {
    float w = in_params.x;
    float h = in_params.y;
    float phase = in_params.z;
    float ang = in_params.w;

    vec3 rightDir = (ang < 0.0) ? uCamRight : vec3(cos(ang), 0.0, sin(ang));
    float swayX = sin(uTime * 3.9 + phase + in_pos.y * 2.1) * 0.14 * pow(in_pos.y, 1.5);
    float swayZ = cos(uTime * 3.1 + phase * 1.6 + in_pos.y * 1.7) * 0.10 * pow(in_pos.y, 1.5);

    vec3 wp = in_origin
            + rightDir * (in_pos.x * w)
            + vec3(swayX, in_pos.y * h, swayZ);

    v_uv = vec2(in_pos.x + 0.5, in_pos.y);
    v_seed = phase * 19.7;
    v_is_smoke = (ang < 0.0) ? 1.0 : 0.0;
    v_world_pos = wp;
    gl_Position = uVP * vec4(wp, 1.0);
}
"""

FIRE_FRAG = """
#version 330 core
in vec2 v_uv;
in float v_seed;
in float v_is_smoke;
in vec3 v_world_pos;

out vec4 frag_color;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform vec3 uSunFogColor;
uniform float uFogDensity;
uniform float uTime;

float fHash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float fNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(fHash(i), fHash(i + vec2(1.0, 0.0)), u.x),
        mix(fHash(i + vec2(0.0, 1.0)), fHash(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fFbm(vec2 p) {
    float v = 0.0;
    float a = 0.55;
    for (int i = 0; i < 3; i++) {
        v += a * fNoise(p);
        p = p * 2.08 + vec2(7.3, -4.1);
        a *= 0.45;
    }
    return v;
}

void main() {
    float xDist = abs(v_uv.x - 0.5) * 2.0;
    float camDist = length(v_world_pos - uCamPos);
    vec3 viewDir = (v_world_pos - uCamPos) / max(camDist, 0.001);

    if (v_is_smoke > 0.5) {
        // Rising wood-smoke wisps + glowing airborne charcoal embers
        float sN = fFbm(vec2(v_uv.x * 3.2 + v_seed, v_uv.y * 3.0 - uTime * 1.15));
        float wMask = smoothstep(0.90, 0.12, xDist + (sN - 0.5) * 0.45);
        float smokeFade = smoothstep(0.18, 0.48, v_uv.y) * smoothstep(1.0, 0.42, v_uv.y);
        float smoke = clamp((sN - 0.34) * 1.65, 0.0, 1.0) * wMask * smokeFade * 0.40;

        float spN = fNoise(vec2(v_uv.x * 16.0 + v_seed * 2.1, v_uv.y * 14.0 - uTime * 3.4));
        float sparks = smoothstep(0.87, 0.96, spN) * smoothstep(0.05, 0.45, v_uv.y) * smoothstep(0.95, 0.35, v_uv.y) * wMask;

        float a = max(smoke, sparks * 0.92);
        if (a < 0.02) discard;

        vec3 smokeCol = mix(uSkyColor * 0.48, vec3(0.42, 0.38, 0.35), 0.72);
        vec3 sparkCol = vec3(3.4, 1.25, 0.18);
        vec3 col = mix(smokeCol, sparkCol, clamp(sparks / max(a, 0.01), 0.0, 1.0));
        float fog = 1.0 - exp(-pow(camDist * uFogDensity, 1.35));
        vec3 fogCol = mix(uFogColor, uSunFogColor, pow(max(dot(viewDir, normalize(uSunDir)), 0.0), 5.0) * 0.72);
        col = mix(col, fogCol, clamp(fog, 0.0, 0.96));
        frag_color = vec4(col, a);
        return;
    }

    // Flickering multi-tongue bronze brazier flames
    float turb = fFbm(vec2(v_uv.x * 3.8 + v_seed, v_uv.y * 2.5 - uTime * 2.65));
    float turbFine = fNoise(vec2(v_uv.x * 7.5 - v_seed * 1.3, v_uv.y * 5.2 - uTime * 3.9));
    float flameHalfW = mix(0.86, 0.14, pow(v_uv.y, 0.72)) + (turb - 0.5) * 0.44;
    float edgeMask = smoothstep(flameHalfW, max(0.02, flameHalfW - 0.34), xDist);
    float vertMask = smoothstep(0.0, 0.12, v_uv.y) * smoothstep(1.0, 0.18, v_uv.y);
    float core = clamp(edgeMask * vertMask * (0.48 + 0.78 * turb + 0.30 * turbFine), 0.0, 1.0);
    float flameAlpha = smoothstep(0.18, 0.62, core);
    if (flameAlpha < 0.02) discard;

    // Realistic olive-wood fire blackbody color gradient (deep ember red -> fiery orange -> hot gold core)
    vec3 colOuter = vec3(1.45, 0.24, 0.02);
    vec3 colMid   = vec3(2.35, 0.78, 0.08);
    vec3 colCore  = vec3(2.90, 1.65, 0.36);
    float heat = clamp(core * mix(1.15, 0.55, v_uv.y), 0.0, 1.0);
    vec3 fireCol = mix(colOuter, colMid, smoothstep(0.15, 0.55, heat));
    fireCol = mix(fireCol, colCore, smoothstep(0.55, 0.92, heat));

    float fog = 1.0 - exp(-pow(camDist * uFogDensity, 1.35));
    vec3 fogCol = mix(uFogColor, uSunFogColor, pow(max(dot(viewDir, normalize(uSunDir)), 0.0), 5.0) * 0.72);
    fireCol = mix(fireCol, fogCol, clamp(fog, 0.0, 0.92) * 0.6);
    frag_color = vec4(fireCol, flameAlpha * 0.92);
}
"""

FOUNTAIN_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_params; // x=mode(0 pool/well, 1 stream, 2 splash ring), y=speed, z=depth/phase

uniform mat4 uVP;
uniform float uTime;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_params;

void main() {
    vec3 p = in_pos;
    if (in_params.x > 0.5 && in_params.x < 1.5) {
        // Silky living shimmer along parabolic fountain streams
        float flutter = sin(in_uv.y * 10.0 - uTime * in_params.y * 2.2 + in_params.z) * 0.024 * sin(in_uv.y * 3.14159);
        p += normalize(in_norm + vec3(0.0, 0.001, 0.0)) * flutter;
    } else if (in_params.x < 0.5) {
        float rr = length(in_uv - vec2(0.5)) * 2.0;
        p.y += sin(rr * 14.0 - uTime * in_params.y + in_params.z) * 0.010;
    }
    v_world_pos = p;
    v_normal = normalize(in_norm);
    v_uv = in_uv;
    v_params = in_params;
    gl_Position = uVP * vec4(p, 1.0);
}
"""

FOUNTAIN_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_params;

out vec4 frag_color;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform vec3 uSunFogColor;
uniform float uFogDensity;
uniform float uTime;

float fwHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float fwNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(fwHash(i), fwHash(i + vec2(1.0, 0.0)), u.x),
        mix(fwHash(i + vec2(0.0, 1.0)), fwHash(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

void main() {
    vec3 V = normalize(uCamPos - v_world_pos);
    vec3 L = normalize(uSunDir);
    float dist = length(uCamPos - v_world_pos);
    float mode = v_params.x;
    float spd = v_params.y;
    float ph = v_params.z;

    if (mode > 1.5) {
        // Mode 2: Expanding concentric jet impact splash ring on water surface
        float r = length(v_uv - vec2(0.5));
        float edge = smoothstep(0.50, 0.14, r);
        if (edge < 0.01) discard;
        float ring1 = pow(0.5 + 0.5 * sin(r * 34.0 - uTime * 7.5 + ph), 3.0);
        float ring2 = fwNoise(v_uv * 16.0 - vec2(uTime * 1.6, uTime * 1.1));
        float foamA = edge * clamp(ring1 * 0.72 + ring2 * 0.45, 0.0, 1.0) * 0.85;
        vec3 col = mix(vec3(0.74, 0.92, 0.96), vec3(0.98, 0.99, 1.0), 0.7) * (vec3(0.62) + uSunColor * 0.24);
        frag_color = vec4(col, foamA);
        return;
    }

    if (mode > 0.5) {
        // Mode 1: Silky continuous crystal parabolic water stream
        float tFlow = uTime * spd;
        float s1 = fwNoise(vec2(v_uv.x * 6.0, v_uv.y * 7.5 - tFlow));
        float s2 = fwNoise(vec2(v_uv.x * 12.0 + 3.1, v_uv.y * 14.0 - tFlow * 1.45));
        float streak = smoothstep(0.22, 0.84, s1 * 0.55 + s2 * 0.45);
        vec3 N = normalize(v_normal + vec3((s1 - 0.5) * 0.28, (s2 - 0.5) * 0.22, (s1 - 0.5) * 0.28));
        float fresnel = 0.10 + 0.90 * pow(1.0 - max(dot(N, V), 0.0), 3.2);
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), 96.0) * 1.85;

        vec3 waterCore = vec3(0.32, 0.72, 0.80) * (vec3(0.58) + uSkyColor * 0.42);
        vec3 foamSilk = vec3(0.95, 0.99, 1.0) * (vec3(0.68) + uSunColor * 0.24);
        float aerate = clamp(streak * 0.62 + fresnel * 0.48 + smoothstep(0.65, 1.0, v_uv.y) * 0.35, 0.0, 1.0);
        vec3 col = mix(waterCore, foamSilk, aerate) + uSunColor * spec;
        float alpha = clamp(mix(0.62, 0.92, aerate), 0.0, 0.95);
        float fog = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
        col = mix(col, uFogColor, clamp(fog, 0.0, 0.92));
        frag_color = vec4(col, alpha);
        return;
    }

    // Mode 0: Fountain pool (ph < 0.5) or shadowed stone well water (ph >= 0.5)
    float rCent = length(v_uv - vec2(0.5)) * 2.0;
    float rip1 = sin(rCent * 28.0 - uTime * spd + ph);
    float rip2 = sin(abs(rCent - 0.62) * 32.0 - uTime * (spd * 1.35));
    float nx = fwNoise(v_world_pos.xz * 3.8 + vec2(uTime * 0.65, -uTime * 0.52)) - 0.5;
    float nz = fwNoise(v_world_pos.xz * 5.2 + vec2(-uTime * 0.48, uTime * 0.72)) - 0.5;
    vec2 radialDir = normalize(v_uv - vec2(0.5) + vec2(1e-5, 0.0));
    vec3 N = normalize(v_normal + vec3(nx * 0.16 + radialDir.x * (rip1 + rip2) * 0.06, 0.0, nz * 0.16 + radialDir.y * (rip1 + rip2) * 0.06));

    float ndotv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 4.2);
    vec3 R = reflect(-V, N);
    vec3 skyRefl = mix(uFogColor * 0.96, uSkyColor * 0.98, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 220.0) * 2.2 + pow(max(dot(N, H), 0.0), 36.0) * 0.25;

    float isWell = step(0.5, ph);
    vec3 poolBase = mix(vec3(0.05, 0.34, 0.40), vec3(0.02, 0.11, 0.16), isWell);
    float caus = smoothstep(0.45, 0.95, fwNoise(v_world_pos.xz * 2.6 + vec2(uTime * 0.35, uTime * 0.28)));
    poolBase += vec3(0.04, 0.14, 0.15) * caus * (1.0 - isWell * 0.75);

    vec3 col = mix(poolBase, skyRefl, fresnel * mix(0.68, 0.84, isWell)) + uSunColor * spec * mix(1.0, 0.55, isWell);
    float splashZone = (1.0 - isWell) * clamp(pow(max(0.0, 1.0 - abs(rCent - 0.66) * 6.5), 2.0) + pow(max(0.0, 1.0 - rCent * 5.0), 2.0), 0.0, 1.0);
    col = mix(col, vec3(0.88, 0.97, 0.99), splashZone * 0.48);

    float alpha = mix(0.82, 0.91, fresnel);
    float fog = 1.0 - exp(-pow(dist * uFogDensity, 1.35));
    vec3 fogCol = mix(uFogColor, uSunFogColor, pow(max(dot(-V, L), 0.0), 5.0) * 0.72);
    col = mix(col, fogCol, clamp(fog, 0.0, 0.95));
    frag_color = vec4(col, alpha);
}
"""
