// Correctly rounded float ops where Vulkan allows slack: exp (as f64 exp rounded once, for
// x <= 0), division and sqrt, through float-float arithmetic (precise: no contraction).
vec2 quickSum(float a, float b) {
    precise float s = a + b;
    precise float e = b - (s - a);
    return vec2(s, e);
}
vec2 twoSum(float a, float b) {
    precise float s = a + b;
    precise float bb = s - a;
    precise float e = (a - (s - bb)) + (b - bb);
    return vec2(s, e);
}
vec2 split(float a) {
    precise float t = 4097.0 * a;
    precise float hi = t - (t - a);
    precise float lo = a - hi;
    return vec2(hi, lo);
}
vec2 twoProd(float a, float b) {
    precise float p = a * b;
    vec2 x = split(a), y = split(b);
    precise float e = ((x.x * y.x - p) + x.x * y.y + x.y * y.x) + x.y * y.y;
    return vec2(p, e);
}
vec2 ddAdd(vec2 a, vec2 b) {
    vec2 s = twoSum(a.x, b.x);
    precise float e = s.y + a.y + b.y;
    return quickSum(s.x, e);
}
vec2 ddMul(vec2 a, vec2 b) {
    vec2 q = twoProd(a.x, b.x);
    precise float e = q.y + (a.x * b.y + a.y * b.x);
    return quickSum(q.x, e);
}

// a / b, correctly rounded (bar ties within 2^-40 of an ulp)
float divRn(float a, float b) {
    if (b == 0.f || isinf(b) || isnan(a) || isinf(a)) return a / b;
    float q = a / b;
    vec2 pe = twoProd(q, b);
    precise float r = (a - pe.x) - pe.y;
    precise float q1 = q + r / b;
    return q1;
}

// sqrt(x), correctly rounded
float sqrtRn(float x) {
    if (x <= 0.f || isinf(x) || isnan(x)) return sqrt(x);
    float s = sqrt(x);
    vec2 pe = twoProd(s, s);
    precise float r = (x - pe.x) - pe.y;
    precise float s1 = s + r / (2.f * s);
    return s1;
}

// exp(x) for x <= 0, as f32(exp(f64(x)))
float expRn(float x) {
    if (x < -104.f) return 0.f;
    if (x == 0.f) return 1.f;
    float k = round(x * 1.4426950408889634f);
    precise float rh = x - k * 0.693145751953125; // exact
    vec2 r = ddAdd(vec2(rh, 0.f), twoProd(-k, 1.428606765330187e-06));
    r = ddAdd(r, vec2(-k * 5.497923148104107e-14, 0.f));
    const float ch[14] = float[14](1.0, 1.0, 0.5, 0.1666666716337204, 0.0416666679084301, 0.008333333767950535,
        0.0013888889225199819, 0.00019841270113829523, 2.4801587642286904e-05, 2.7557318844628753e-06,
        2.755731998149713e-07, 2.5052107943679403e-08, 2.0876755879584152e-09, 1.6059044372074283e-10);
    const float cl[14] = float[14](0.0, 0.0, 0.0, -4.967053879312289e-09, -1.2417634698280722e-09, -4.34617203337595e-10,
        -3.3631094437103215e-11, -2.725596874933456e-12, -3.40699609366682e-13, 3.793571224297229e-14,
        -7.575112209051195e-15, 4.4176230446483665e-16, 1.1082839147459852e-16, -5.352526511562726e-18);
    vec2 s = vec2(ch[13], cl[13]);
    for (int n = 12; n >= 0; n--) s = ddAdd(ddMul(s, r), vec2(ch[n], cl[n]));
    return ldexp(s.x, int(k));
}
