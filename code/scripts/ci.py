import math
def wilson(k,n,z=1.96):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-h,c+h
def ci(k,n): lo,hi=wilson(k,n); return f"{100*k/n:.1f} [{100*lo:.1f}–{100*hi:.1f}]"
