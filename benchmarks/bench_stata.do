version 19
set more off
args mode input
import delimited using "`input'", clear varnames(1) asdouble
timer clear
if "`mode'" == "pool" {
    mi import flong, m(imp) id(personrow) imputed(tenure) clear
    timer on 1
    quietly mi estimate, post: regress ln_wage tenure
    timer off 1
    matrix b = e(b)
    matrix V = e(V)
    quietly timer list 1
    file open result using result.txt, write replace
    file write result %24.17g (1000*r(t1)) " " %24.17g (b[1,2]) " " %24.17g (b[1,1]) " " %24.17g (V[2,2]) " " %24.17g (V[1,2]) " " %24.17g (V[1,1]) _n
}
else {
    keep tenure ln_wage
    generate byte absent = missing(tenure)
    mi set flong
    mi register imputed tenure
    mi register regular ln_wage absent
    timer on 1
    quietly mi impute chained (pmm, knn(5)) tenure = ln_wage, add(10) burnin(1) rseed(42)
    timer off 1
    quietly summarize tenure if absent & _mi_m>0, meanonly
    assert r(N)==4330
    scalar imputedmean = r(mean)
    quietly timer list 1
    file open result using result.txt, write replace
    file write result %24.17g (1000*r(t1)) " " %24.17g (imputedmean) _n
}
file close result
