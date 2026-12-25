precision highp float;

varying highp vec2 v_uv;
uniform float vTime;

#define EFFECT_PI 3.1415
#define TWO_EFFECT_PI 6.283
#define MATH_PI 3.14159265359
#define TWO_MATH_PI 6.28318530718
#define INV_TWO_EFFECT_PI 0.15915963712

float tri(float x){return abs(fract(x) - 0.5);}
vec3 tri3(vec3 p){
    float triangleX = tri(p.x);
    return vec3(
        tri(p.z + tri(p.y * 20.0)),
        tri(p.z + triangleX),
        tri(p.y + triangleX)
    );
}

void advanceNoise(inout vec3 p, inout vec3 base, inout float z, inout float result, float timeShift) {
    vec3 displacement = tri3(base * 0.01);
    p += displacement + timeShift;
    base *= 4.0;
    z *= 0.9;
    p *= 1.6;
    result += tri(p.z + tri(0.6 * p.x + 0.1 * tri(p.y))) / z;
}

float triNoise3D(vec3 p) {
    float z = 0.4;
    float result = 0.1;
    vec3 base = p;
    float timeShift = vTime * 0.01;
    // Explicit calls follow the worker: a loop changes rounding in the angular lookup.
    advanceNoise(p, base, z, result, timeShift);
    advanceNoise(p, base, z, result, timeShift);
    advanceNoise(p, base, z, result, timeShift);
    advanceNoise(p, base, z, result, timeShift);
    advanceNoise(p, base, z, result, timeShift);
    return smoothstep(0.0, 8.0, result + sin(result + sin(z) * 2.8) * 2.2);
}

float getRawSpark(float angleIndex) {
    float angle = angleIndex * TWO_EFFECT_PI;
    float shiftedAngle = angle + EFFECT_PI;
    if (shiftedAngle > MATH_PI) {
        shiftedAngle -= TWO_MATH_PI;
    }

    float shiftedIndex = shiftedAngle * INV_TWO_EFFECT_PI;
    float seamAngle = (shiftedAngle + EFFECT_PI) * 0.5;
    float seamWeight = smoothstep(0.9, 1.0, sin(seamAngle));
    float spark = triNoise3D(vec3(angleIndex, 0.0, 0.0));

    if (seamWeight > 0.0) {
        float seamSpark = triNoise3D(vec3(shiftedIndex, 0.0, shiftedIndex));
        spark = mix(spark, seamSpark, seamWeight);
    }
    return spark;
}

void main() {
    float angleIndex = v_uv.x - 0.5;
    gl_FragColor = vec4(getRawSpark(angleIndex), 0.0, 0.0, 1.0);
}
