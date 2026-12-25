precision highp float;

varying highp vec2 v_uv;

uniform vec2 vScreenSize;
uniform float vSceneOffsetY;
uniform float vScale;
uniform vec3 vColorBackground;
uniform vec3 vColor[6];
uniform vec4 vBlobParams[3];
uniform float vAudio[3];
uniform float vReact[3];
uniform sampler2D vNoiseCache;
uniform sampler2D vSparkLut;

#define INV_TWO_EFFECT_PI 0.15915963712
#define CIRCLE_WIDTH_BASE 0.8
#define CIRCLE_WIDTH_STEP 0.2
#define SPARK_STRENGTH_BASE 1.0
#define SPARK_STRENGTH_STEP 0.3
#define CIRCLE_RADIUS_BASE 0.95
#define CIRCLE_RADIUS_STEP 0.15

float shapeSpark(float rawSpark) {
    float spark2 = rawSpark * rawSpark;
    float spark4 = spark2 * spark2;
    float spark8 = spark4 * spark4;
    float spark = rawSpark * 0.2 + spark8 * spark2;
    float gateInput = clamp(0.3 / max(spark, 0.00001), 0.0, 1.0);
    float gate = gateInput * gateInput * (3.0 - 2.0 * gateInput);
    return spark * gate;
}

vec2 getEffectUv() {
    float invMinScreenScale = 1.0 / (min(vScreenSize.x, vScreenSize.y) * vScale);
    return ((v_uv - vec2(0.5, 0.5 - vSceneOffsetY)) * 2.0) * vScreenSize * invMinScreenScale;
}

vec4 makeBlobFromCachedNoise(
    vec2 uv,
    float baseLen,
    float layerNoise,
    float blob,
    vec3 color1,
    vec3 color2,
    float width,
    float baseReaction,
    float likeReaction,
    float audioStrength,
    vec4 blobParams
) {
    float outerRadius = blob + width * 0.5
        + baseReaction * (1.0 + max(likeReaction, audioStrength * 0.6) * 50.0 * baseReaction);

    if (baseLen >= outerRadius) {
        return vec4(0.0);
    }

    vec2 localUv = uv * (1.0 - likeReaction * 0.5) + blobParams.xy;
    float localLen = length(localUv);
    float distanceToNoise = abs(localLen - layerNoise);

    float innerEdge = layerNoise + 0.1 + blobParams.z;
    float alpha = 1.0 - smoothstep(layerNoise, innerEdge, localLen);
    float outerMask = 1.0 - smoothstep(0.5, outerRadius, baseLen);
    alpha *= outerMask;

    float strength = max(likeReaction, audioStrength);
    float intensity = 0.15 * (1.0 + 1.5 * blobParams.w) + 0.3 * strength;
    float glow = intensity / (1.0 + 11.0 * distanceToNoise);

    vec3 color = clamp(mix(color1, color2, localUv.y * 2.0) + glow, 0.0, 1.0);
    color += 0.6 * likeReaction * (1.0 - smoothstep(0.2, outerRadius * 0.8, baseLen));
    return vec4(color, alpha);
}

void main() {
    vec2 uv = getEffectUv();
    float baseLen = length(uv);
    float angleIndex = atan(uv.y, uv.x) * INV_TWO_EFFECT_PI;
    float sparkTextureX = fract(angleIndex + 0.5);

    vec4 cachedNoise = texture2D(vNoiseCache, v_uv);
    float sharedNoise = cachedNoise.r * 2.0 - 1.0;
    float spark = shapeSpark(texture2D(vSparkLut, vec2(sparkTextureX, 0.5)).r);

    vec3 color = vColorBackground;
    for (int i = 0; i < VIBE_LAYERS; ++i) {
        float layer = float(i);
        vec4 blobColor = makeBlobFromCachedNoise(
            uv, baseLen, cachedNoise[i + 1],
            CIRCLE_RADIUS_BASE - CIRCLE_RADIUS_STEP * layer + 0.3 * sharedNoise,
            vColor[i], vColor[i + 3],
            CIRCLE_WIDTH_BASE - CIRCLE_WIDTH_STEP * layer,
            (SPARK_STRENGTH_BASE - SPARK_STRENGTH_STEP * layer) * spark,
            vReact[i], vAudio[i], vBlobParams[i]
        );
        color = mix(color, blobColor.rgb, blobColor.a);
    }
    gl_FragColor = vec4(color, 1.0);
}
