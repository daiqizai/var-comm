"""Typeset the response from the Markdown master with the local IEEE class."""
from pathlib import Path
import re
def tex(s):
    for a,b in [('_',r'\_'),('%',r'\%'),('S²','S$^2$'),('ρ²',r'$\rho^2$'),('η',r'$\eta$'),('10⁻¹²',r'$10^{-12}$'),('−','$-$'),('–','--'),('×',r'$\times$')]:
        s=s.replace(a,b)
    return re.sub(r'\*\*(.*?)\*\*',r'\\textbf{\1}',s)

out = [r"""\RequirePackage[T1]{fontenc}
\documentclass[11pt,onecolumn,journal,letterpaper]{IEEEtran}
\usepackage{amsmath,booktabs}
\usepackage[hidelinks]{hyperref}
\setlength{\textwidth}{6.68in}
\setlength{\textheight}{9.23in}
\setlength{\oddsidemargin}{-.09in}
\setlength{\topmargin}{-.55in}
\setlength{\headheight}{14pt}
\setlength{\headsep}{18pt}
\renewcommand{\baselinestretch}{1.05}\normalsize
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{2em}
\setlength{\evensidemargin}{-.09in}
\pagestyle{plain}
\makeatletter
\def\@oddhead{\small IEEE Transactions on Wireless Communications\quad $\cdot$\quad S$^2$-PLH\hfill Response to Reviewers\quad \thepage}\let\@evenhead\@oddhead
\def\@oddfoot{}\let\@evenfoot\@oddfoot\makeatother
\raggedbottom
\newcommand{\parthead}[1]{\par\medskip{\Large\bfseries #1\par}\vspace{1pt}\hrule\medskip}
\newcommand{\commenthead}[1]{\par\smallskip{\large\bfseries #1\par}\nobreak}
\begin{document}"""]
for raw in Path("RESPONSE_TO_REVIEWERS_R2.md").read_text().splitlines():
    if not raw: continue
    s=tex(raw)
    if s.startswith("# "):out.append(r"{\LARGE\bfseries "+s[2:]+r"\par}\medskip")
    elif s.startswith("## "):
        if not s.startswith(("## Main","## Section 6")):out.append(r"\clearpage")
        out.append(r"\parthead{"+s[3:]+"}")
    elif s.startswith("### "):out.append(r"\commenthead{"+s[4:]+"}")
    else:out.append(s+r"\par")
Path("response_to_reviewers_r2.tex").write_text("\n".join(out+[r"\end{document}",""]))
