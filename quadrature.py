#!/usr/bin/env python3
"""quadrature - Numerical integration: trapezoid, Simpson, Gauss-Legendre."""
import sys, json, math

def trapezoid(f, a, b, n=100):
    h = (b-a)/n
    return h*(f(a)/2 + sum(f(a+i*h) for i in range(1,n)) + f(b)/2)

def simpson(f, a, b, n=100):
    if n%2: n+=1
    h = (b-a)/n
    s = f(a)+f(b)
    for i in range(1,n):
        s += (4 if i%2 else 2)*f(a+i*h)
    return s*h/3

def gauss_legendre(f, a, b, n=5):
    nodes_weights = {
        2: [(-0.5773502692, 1.0), (0.5773502692, 1.0)],
        3: [(-0.7745966692, 0.5555555556), (0.0, 0.8888888889), (0.7745966692, 0.5555555556)],
        5: [(-0.9061798459, 0.2369268851), (-0.5384693101, 0.4786286705), (0.0, 0.5688888889),
            (0.5384693101, 0.4786286705), (0.9061798459, 0.2369268851)],
    }
    nw = nodes_weights.get(n, nodes_weights[5])
    mid = (a+b)/2; half = (b-a)/2
    return half * sum(w * f(mid + half*x) for x, w in nw)

def adaptive_simpson(f, a, b, tol=1e-10, max_depth=50):
    def _adapt(a, b, fa, fb, fm, whole, depth):
        m = (a+b)/2
        lm = (a+m)/2; rm = (m+b)/2
        flm = f(lm); frm = f(rm)
        left = (m-a)/6*(fa+4*flm+fm)
        right = (b-m)/6*(fm+4*frm+fb)
        if depth >= max_depth or abs(left+right-whole) < 15*tol:
            return left+right+(left+right-whole)/15
        return _adapt(a,m,fa,fm,flm,left,depth+1)+_adapt(m,b,fm,fb,frm,right,depth+1)
    fa, fb = f(a), f(b); fm = f((a+b)/2)
    whole = (b-a)/6*(fa+4*fm+fb)
    return _adapt(a, b, fa, fb, fm, whole, 0)

def main():
    print("Numerical integration demo\n")
    tests = [
        ("sin(x)", math.sin, 0, math.pi, 2.0),
        ("x^2", lambda x: x**2, 0, 1, 1/3),
        ("e^(-x^2)", lambda x: math.exp(-x**2), -2, 2, 1.7642),
    ]
    for name, f, a, b, exact in tests:
        print(f"∫{name} from {a} to {b} (exact≈{exact:.4f}):")
        for method, fn in [("Trapezoid", lambda: trapezoid(f,a,b)),
                           ("Simpson", lambda: simpson(f,a,b)),
                           ("Gauss-5", lambda: gauss_legendre(f,a,b,5)),
                           ("Adaptive", lambda: adaptive_simpson(f,a,b))]:
            val = fn()
            print(f"  {method:10s}: {val:.10f} (err={abs(val-exact):.2e})")
        print()

if __name__ == "__main__":
    main()
