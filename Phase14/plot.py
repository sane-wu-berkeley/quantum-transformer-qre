"""Produce a vector plot from the actual cut trials with only standard LaTeX."""
from pathlib import Path
import csv, math
R=Path(__file__).resolve().parent/'results'
rows=list(csv.DictReader((R/'cut.csv').open()))
out=[r'\begingroup\setlength{\unitlength}{1pt}\small\begin{picture}(438,168)']
def put(x,y,t):
    out.append(r'\put(%.2f,%.2f){%s}'%(x,y,t))
def X(j):return 40+75*j
def Y(v):return 26+20*(math.log10(v)+2)
for j in [-2,-1,0,1,2,3]:
    v=10**j
    put(33,Y(v),r'\makebox(0,0)[r]{%s}'%(f'{v:g}'))
    put(X(0),Y(v),r'{\color{gray}\line(1,0){300}}')
put(0,155,r'\makebox(0,0)[l]{\bfseries Median absolute error on the hardest of six tests}')
for i,n in enumerate([64,256,1024,4096,16384]):
    put(X(i),9,r'\makebox(0,0){%s}'%f'{n:,}')
put(350,9,r'\makebox(0,0)[l]{tokens}')
for k,name,c in [('adaptive_no_mean','No mean','rust'),('adaptive_fixed_mean','8-bit mean','ink'),('adaptive','Scaled bits','teal')]:
    data=sorted((int(x['n']),float(x['median'])) for x in rows if x['method']==k and int(x['H'])*2==int(x['n']))
    assert len(data)==5
    out.append(r'\color{%s}\linethickness{1.3pt}'%c)
    for i,(n,v) in enumerate(data):
        x,y=X(i),Y(v)
        if i:
            out.append(r'\qbezier(%.2f,%.2f)(%.2f,%.2f)(%.2f,%.2f)'%(x0,y0,(x+x0)/2,(y+y0)/2,x,y))
        put(x,y,r'\makebox(0,0){\rule{4pt}{4pt}}')
        x0,y0=x,y
    put(x+9,y,r'\makebox(0,0)[l]{\bfseries %s}'%name)
out.append(r'\end{picture}\endgroup')
(R/'cut_plot.tex').write_text('\n'.join(out)+'\n')

