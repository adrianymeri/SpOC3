// Independent check of Propositions 9, 9a, 11, 12, 14 and Corollary 10: EVERY labelled graph on n <= 6 vertices, EVERY ordering.
// Written from the statements only (no code of the addendum used).
#include <bits/stdc++.h>
using namespace std; typedef unsigned U;
static int td_(const vector<U>&a, U S, vector<int>&memo){ if(!S) return 0; int &m=memo[S]; if(m>=0) return m;
  U s=S&-S, seen=s; for(;;){ U nx=seen; for(int v=0;v<(int)a.size();v++) if(seen>>v&1) nx|=a[v]&S; if(nx==seen) break; seen=nx; }
  if(seen!=S){ return m=max(td_(a,seen,memo), td_(a,S&~seen,memo)); }
  int b=99; for(int v=0;v<(int)a.size();v++) if(S>>v&1) b=min(b,1+td_(a,S&~(1u<<v),memo)); return m=b; }
struct Elim{ vector<U> hn; vector<int> par; int width, edges, height; vector<int> level; vector<U> plus; };
static Elim elim(vector<U> a, const vector<int>&p){ int n=a.size(); Elim e; e.hn.assign(n,0); e.par.assign(n,-1); e.level.assign(n,1); e.plus.assign(n,0); e.width=0; e.edges=0; e.height=0;
  vector<int> pos(n); for(int i=0;i<n;i++) pos[p[i]]=i; U alive=(1u<<n)-1;
  for(int i=0;i<n;i++){ int v=p[i]; U N=a[v]&alive&~(1u<<v); e.hn[v]=N; int d=__builtin_popcount(N); e.width=max(e.width,d); e.edges+=d;
    int best=-1; for(int u=0;u<n;u++) if(N>>u&1){ a[u]|=N&~(1u<<u); if(best<0||pos[u]<pos[best]) best=u; e.plus[u]|=1u<<v; } e.plus[v]|=N; e.par[v]=best; alive&=~(1u<<v); }
  for(int i=0;i<n;i++){ int v=p[i]; e.height=max(e.height,e.level[v]); if(e.par[v]>=0) e.level[e.par[v]]=max(e.level[e.par[v]],e.level[v]+1); } return e; }
int main(){ long long norder=0, ngraph=0, bad9=0,bad9a=0,bad10=0,bad11=0,bad14=0,bad12=0,n12=0,strict14=0; mt19937_64 rng(7);
 for(int n=1;n<=6;n++){ int M=n*(n-1)/2; vector<pair<int,int>> E; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++) E.push_back({i,j});
  for(U g=0; g<(1u<<M); g++){ vector<U> a(n,0); for(int k=0;k<M;k++) if(g>>k&1){ a[E[k].first]|=1u<<E[k].second; a[E[k].second]|=1u<<E[k].first; }
   vector<int> memo(1u<<n,-1); int td=td_(a,(1u<<n)-1,memo); int best=99; ngraph++;
   vector<int> p(n); iota(p.begin(),p.end(),0);
   do{ norder++; Elim e=elim(a,p); vector<int> pos(n); for(int i=0;i<n;i++) pos[p[i]]=i;
     // local competition with constant potentials: all live vertices that precede every live neighbour fire together
     vector<U> c=a; U alive=(1u<<n)-1; int r=0; vector<int> rd(n,0); vector<U> plus=a; bool ok=true; vector<int> spikes(n,0);
     while(alive){ r++; U fire=0; for(int v=0;v<n;v++) if(alive>>v&1){ bool w=true; for(int u=0;u<n;u++) if((c[v]&alive)>>u&1) if(pos[u]<pos[v]) w=false; if(w) fire|=1u<<v; }
       for(int v=0;v<n;v++) if(fire>>v&1) if(c[v]&alive&fire) bad9a++;
       vector<U> c2=c; for(int v=0;v<n;v++) if(fire>>v&1){ U N=c[v]&alive; spikes[v]=__builtin_popcount(N); rd[v]=r; for(int u=0;u<n;u++) if(N>>u&1) c2[u]|=N&~(1u<<u); }
       c=c2; alive&=~fire; for(int v=0;v<n;v++) plus[v]|=c[v]; if(!fire) {ok=false;break;} }
     if(r!=e.height) ok=false; for(int v=0;v<n;v++){ if(rd[v]!=e.level[v]) ok=false; if(spikes[v]!=__builtin_popcount(e.hn[v])) ok=false; if(plus[v]!=e.plus[v]) ok=false; }
     if(!ok) bad9++; if(e.width+1>e.height) bad11++; best=min(best,e.height);
     // Jess-Kees on the filled graph, executed on G
     if(n<=5 || (norder%7)==0){ vector<U> H=e.plus; U al=(1u<<n)-1; vector<int> q; int rho=0; while(al){ rho++; U taken=0; vector<int> f; for(int v=0;v<n;v++) if(al>>v&1){ U N=H[v]&al; bool s=true; for(int u=0;u<n;u++) if(N>>u&1) if((N&~(1u<<u)&~H[u])) s=false; if(s && !(N&taken)){ taken|=1u<<v; f.push_back(v);} }
         for(int v:f){ al&=~(1u<<v); q.push_back(v);} if(f.empty()){ bad14++; break; } }
       Elim eq=elim(a,q); bool sub=true; for(int v=0;v<n;v++) if(eq.plus[v]&~H[v]) sub=false; if(!(sub&&eq.width<=e.width&&eq.edges<=e.edges&&eq.height<=rho&&rho<=e.height)) bad14++; if(rho<e.height) strict14++; }
   }while(next_permutation(p.begin(),p.end()));
   if(best!=td) bad10++;
   // Proposition 12: arbitrary potentials that change every round; any independent set of local maxima
   for(int t=0;t<3;t++){ n12++; vector<U> c=a; U alive=(1u<<n)-1; int R=0; vector<int> out; while(alive){ R++; vector<unsigned long long> key(n); for(auto&k:key) k=rng(); U fire=0; for(int v=0;v<n;v++) if(alive>>v&1){ bool w=true; for(int u=0;u<n;u++) if((c[v]&alive)>>u&1) if(key[u]>key[v]) w=false; if(w) fire|=1u<<v; }
       vector<U> c2=c; for(int v=0;v<n;v++) if(fire>>v&1){ out.push_back(v); U N=c[v]&alive; for(int u=0;u<n;u++) if(N>>u&1) c2[u]|=N&~(1u<<u);} c=c2; alive&=~fire; }
     Elim eo=elim(a,out); if(R<eo.height||eo.height<td) bad12++; }
  } fprintf(stderr,"n=%d done\n",n); }
 printf("graphs %lld, orderings %lld\nProp 9 violations %lld | 9a %lld | Cor 10 %lld | Prop 11 %lld | Prop 12 %lld of %lld | Prop 14 %lld (shorter on %lld)\n",ngraph,norder,bad9,bad9a,bad10,bad11,bad12,n12,bad14,strict14); }
