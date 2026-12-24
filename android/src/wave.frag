/* Mobile, opaque, three-layer variant of vibeAnimation.js.
   The scene is square and centred above the Android playback controls. */
precision highp float;

uniform vec2 vScreenSize;
uniform float vTime;
uniform float vScale;
uniform float vSceneOffsetY;
uniform vec3 vColor[6];
uniform vec3 vRotation[3];
uniform float vAudio[3];
uniform float vReact[3];

vec4 permute(vec4 x) {
    return mod((34.0 * x + 1.0) * x, 289.0);
}

// Four corners of the simplex, with gradients on an octahedron.
float simplex(vec3 p) {
    const float skew = 0.3333333;
    const float unskew = 0.1666667;
    vec3 cell = floor(p + dot(p, vec3(skew)));
    vec3 a = p - cell + dot(cell, vec3(unskew));
    vec3 order = step(a.yzx, a);
    vec3 first = min(order, 1.0 - order.zxy);
    vec3 second = max(order, 1.0 - order.zxy);
    vec3 b = a - first + unskew;
    vec3 c = a - second + 2.0 * unskew;
    vec3 d = a - 1.0 + 3.0 * unskew;

    cell = mod(cell, 289.0);
    vec4 hash = permute(cell.z + vec4(0.0, first.z, second.z, 1.0));
    hash = permute(hash + cell.y + vec4(0.0, first.y, second.y, 1.0));
    hash = permute(hash + cell.x + vec4(0.0, first.x, second.x, 1.0));
    const float stepSize = 1.0 / 7.0;
    vec4 index = hash - 49.0 * floor(hash * stepSize * stepSize);
    vec4 column = floor(index * stepSize);
    vec4 row = floor(index - column * 7.0);
    vec4 x = column * (2.0 * stepSize) + (0.5 * stepSize - 1.0);
    vec4 y = row * (2.0 * stepSize) + (0.5 * stepSize - 1.0);
    vec4 z = 1.0 - abs(x) - abs(y);
    vec4 fold = step(z, vec4(0.0));
    x -= fold * (floor(x) * 2.0 + 1.0);
    y -= fold * (floor(y) * 2.0 + 1.0);

    vec4 norm = 1.79284291400159 - 0.85373472095314 * (x*x + y*y + z*z);
    vec4 dots = x * vec4(a.x, b.x, c.x, d.x)
              + y * vec4(a.y, b.y, c.y, d.y)
              + z * vec4(a.z, b.z, c.z, d.z);
    vec4 weight = max(0.6 - vec4(dot(a,a), dot(b,b), dot(c,c), dot(d,d)), 0.0);
    weight *= weight;
    return 42.0 * dot(weight * weight, dots * norm);
}

float triangle(float x) {
    return abs(fract(x) - 0.5);
}

float rays(vec3 p) {
    float weight = 0.4;
    float value = 0.1;
    vec3 base = p;
    for (int i = 0; i < 5; ++i) {
        vec3 q = base * 0.01;
        vec3 delta = vec3(triangle(q.z + triangle(q.y * 20.0)),
                          triangle(q.z + triangle(q.x)),
                          triangle(q.y + triangle(q.x)));
        p = (p + (delta + vTime * 0.1 * 0.1)) * 1.6;
        base *= 4.0;
        weight *= 0.9;
        value += triangle(p.z + triangle(0.6 * p.x + 0.1 * triangle(p.y))) / weight;
    }
    return smoothstep(0.0, 8.0, value + sin(value + sin(weight) * 2.8) * 2.2);
}

vec2 rotate(vec2 p, float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return vec2(p.x * c - p.y * s, p.x * s + p.y * c);
}

float spark(vec2 p) {
    const float pi = 3.1415;
    float angle = atan(p.y, p.x) / pi * 0.5;
    vec2 opposite = rotate(p, pi);
    float other = atan(opposite.y, opposite.x) / pi * 0.5;
    float seam = smoothstep(0.9, 1.0, sin((other + 0.5) * pi));
    float value = mix(rays(vec3(angle, 0.0, 0.0)), rays(vec3(other, 0.0, other)), seam);
    value = 0.2 * value + pow(value, 10.0);
    return smoothstep(0.0, max(value, 0.00001), 0.3) * value;
}

void main() {
    vec2 uv = gl_FragCoord.xy / vScreenSize - vec2(0.5, 0.5 - vSceneOffsetY);
    uv *= 2.0 * vScreenSize / vScreenSize.x / vScale;
    float distanceToCenter = length(uv);
    float edge = spark(uv * 2.0);
    float noise = simplex(vec3(uv * 1.2, vTime * 0.5)) * 0.3;
    vec3 color = vec3(0.0);
    for (int i = 0; i < 3; ++i) {
        float layer = float(i);
        float offset = 1.57 * layer;
        float base = (1.0 - 0.3 * layer) * edge;
        float reaction = max(vReact[i], 0.6 * vAudio[i]);
        float outer = 0.95 - 0.15 * layer + noise + (0.8 - 0.2 * layer) * 0.5
                    + base * (1.0 + reaction * 50.0 * base);
        vec2 p = uv * (1.0 - 0.5 * vReact[i]) + rotate(vRotation[i].xy, vTime * vRotation[i].z);
        float radius = simplex(vec3(p * 1.2 + offset, vTime * 0.5 + offset)) * 0.5 + 0.5;
        float dist = length(p);
        // smoothstep with decreasing edges is undefined on GLES.
        float alpha = 1.0 - smoothstep(radius, radius + 0.1 + (sin(vTime + offset) + 1.0), dist);
        alpha *= 1.0 - smoothstep(0.5, outer, distanceToCenter);
        float strength = 0.15 * (1.0 - 0.75 * sin(vTime * 2.0 + offset * 0.5))
                       + 0.3 * max(vReact[i], vAudio[i]);
        float light = strength / (1.0 + 11.0 * abs(dist - radius));
        vec3 gradient = mix(vColor[i], vColor[i + 3], p.y * 2.0);
        float flash = 0.6 * vReact[i] * (1.0 - smoothstep(0.2, outer * 0.8, distanceToCenter));
        color = mix(color, clamp(gradient + light, 0.0, 1.0) + flash, alpha);
    }
    gl_FragColor = vec4(color, 1.0);
}
