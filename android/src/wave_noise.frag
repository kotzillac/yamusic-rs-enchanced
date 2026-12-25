precision highp float;

varying highp vec2 v_uv;

uniform vec2 vScreenSize;
uniform float vSceneOffsetY;
uniform float vTime;
uniform float vScale;
uniform vec4 vBlobParams[3];
uniform float vReact[3];

vec4 permute(vec4 x){return mod(((x*34.0)+1.0)*x, 289.0);}
vec4 taylorInvSqrt(vec4 r){return 1.79284291400159 - 0.85373472095314 * r;}

float snoise3(vec3 v) {
    const vec2 C = vec2(0.1666667, 0.3333333);
    const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);

    vec3 i = floor(v + dot(v, C.yyy));
    vec3 x0 = v - i + dot(i, C.xxx);

    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);

    vec3 x1 = x0 - i1 + C.xxx;
    vec3 x2 = x0 - i2 + 2.0 * C.xxx;
    vec3 x3 = x0 - 1.0 + 3.0 * C.xxx;

    i = mod(i, 289.0);
    vec4 p = permute(permute(permute(
                          i.z + vec4(0.0, i1.z, i2.z, 1.0))
                      + i.y + vec4(0.0, i1.y, i2.y, 1.0))
                      + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    float n_ = 0.142857142857;
    vec3 ns = n_ * D.wyz - D.xzx;

    vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
    vec4 x_ = floor(j * ns.z);
    vec4 y_ = floor(j - 7.0 * x_);

    vec4 x = x_ * ns.x + ns.yyyy;
    vec4 y = y_ * ns.x + ns.yyyy;
    vec4 h = 1.0 - abs(x) - abs(y);

    vec4 b0 = vec4(x.xy, y.xy);
    vec4 b1 = vec4(x.zw, y.zw);
    vec4 s0 = floor(b0) * 2.0 + 1.0;
    vec4 s1 = floor(b1) * 2.0 + 1.0;
    vec4 sh = -step(h, vec4(0.0));
    vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

    vec3 p0 = vec3(a0.xy, h.x);
    vec3 p1 = vec3(a0.zw, h.y);
    vec3 p2 = vec3(a1.xy, h.z);
    vec3 p3 = vec3(a1.zw, h.w);
    vec4 norm = taylorInvSqrt(vec4(
        dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)
    ));
    p0 *= norm.x;
    p1 *= norm.y;
    p2 *= norm.z;
    p3 *= norm.w;

    vec4 m = max(0.6 - vec4(
        dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)
    ), 0.0);
    m *= m;
    return 42.0 * dot(m * m, vec4(
        dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)
    ));
}

vec2 getEffectUv() {
    float invMinScreenScale = 1.0 / (min(vScreenSize.x, vScreenSize.y) * vScale);
    return ((v_uv - vec2(0.5, 0.5 - vSceneOffsetY)) * 2.0) * vScreenSize * invMinScreenScale;
}

float getLayerNoise(vec2 uv, float reaction, vec2 noiseOffset, float offset) {
    vec2 localUv = uv * (1.0 - reaction * 0.5) + noiseOffset;
    return clamp(
        snoise3(vec3(localUv * 1.2 + offset, vTime * 0.5 + offset)) * 0.5 + 0.5,
        0.0,
        1.0
    );
}

void main() {
    vec2 uv = getEffectUv();
    float sharedNoise = clamp(snoise3(vec3(uv * 1.2, vTime * 0.5)), -1.0, 1.0);

    float layerNoise0 = getLayerNoise(uv, vReact[0], vBlobParams[0].xy, 0.00);
    float layerNoise1 = getLayerNoise(uv, vReact[1], vBlobParams[1].xy, 1.57);
    float layerNoise2 = 0.5;
#if VIBE_LAYERS == 3
    layerNoise2 = getLayerNoise(uv, vReact[2], vBlobParams[2].xy, 3.14);
#endif
    gl_FragColor = vec4(
        sharedNoise * 0.5 + 0.5,
        layerNoise0,
        layerNoise1,
        layerNoise2
    );
}
