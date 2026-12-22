"use strict";
/* The Share card, two kinds: "Best this session" (best decode and prefill) and "Bench" (the four fixtures). A 1200x630 canvas (contour terrain, mark, model, figures, hardware, date, engine build) in a
   dialog over a dimmed, blurred page. The close, Copy image and Download controls are DOM over the canvas, so the exported PNG is
   clean. The card is always English: it is an image to post, and the canvas fonts are Geist's Latin subset.
   BTShare.open({ model, dec, pre, gpu, cpu, build }) draws the best card from topbar.js; with bench (bench.js's result) it draws the Bench card, and again adds a Run again button.
   Both cards have a second look, Salty's (drawSalty); Switch style flips between the two. */
function mulberry(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function makeNoise(seed){const r=mulberry(seed),P=[];for(let i=0;i<256*256;i++)P.push(r());
 const g=(x,y)=>P[((y&255)<<8)|(x&255)],sm=t=>t*t*(3-2*t);
 const v=(x,y)=>{const xi=Math.floor(x),yi=Math.floor(y),fx=sm(x-xi),fy=sm(y-yi);
  return (g(xi,yi)*(1-fx)+g(xi+1,yi)*fx)*(1-fy)+(g(xi,yi+1)*(1-fx)+g(xi+1,yi+1)*fx)*fy};
 return(x,y)=>{let a=0,amp=.5,f=1;for(let o=0;o<5;o++){a+=amp*v(x*f,y*f);f*=2;amp*=.5}return a/.97}}
const ramp=t=>{ // 0..1 : deep ember -> ember -> hot yellow
 const st=[[0,[184,64,26]],[.5,[242,102,43]],[1,[255,181,71]]];
 for(let i=1;i<st.length;i++)if(t<=st[i][0]){const a=st[i-1],b=st[i],u=(t-a[0])/(b[0]-a[0]);return a[1].map((c,k)=>Math.round(c+(b[1][k]-c)*u))}
 return st[2][1]};
const ST=[null,[[3,2]],[[2,1]],[[3,1]],[[0,1]],[[3,0],[2,1]],[[0,2]],[[3,0]],[[3,0]],[[0,2]],[[0,1],[3,2]],[[0,1]],[[3,1]],[[2,1]],[[3,2]],null];
/* The contour terrain, one copy for the Share card and the locked screen: a fresh noise field with an elongated ridge, contour lines
   (grey, then ember on the high ones) faded by opt.fade(x,y,hot) in 0..1, a base fill and a balanced grain. c is the canvas, W x H the
   layout size (the backing store is W*dpr), opt.ridge = [cx0,cxSpan,cy0,cySpan] in 0..1 of the canvas. */
function drawTerrain(c,W,H,dpr,opt){
 c.width=W*dpr;c.height=H*dpr;const x=c.getContext("2d");x.scale(dpr,dpr);
 x.fillStyle="#090B0D";x.fillRect(0,0,W,H);
 // a new terrain each time: the noise and the ridge's place and angle
 const sd=(Math.random()*4294967296)>>>0,rr=mulberry(sd^0x9e3779b9),[c0,cs,y0,ys]=opt.ridge,cx=c0+cs*rr(),cy=y0+ys*rr(),an=(rr()-.5)*.6,ca=Math.cos(.64+an),sa=Math.sin(.64+an);
 const nz=makeNoise(sd),CS=6,gw=Math.ceil(W/CS)+2,gh=Math.ceil(H/CS)+2,F=new Float32Array(gw*gh),asp=W/H/1.9;
 for(let j=0;j<gh;j++)for(let i=0;i<gw;i++){
  const px=i*CS/W,py=j*CS/H,wx=(nz(px*2.1*asp+9,py*2.1)-.5)*.5,wy=(nz(px*2.1*asp,py*2.1+17)-.5)*.5;
  let h=nz((px*asp+wx)*3.4,(py+wy)*3.4*.6)*.62;
  const dx=(px-cx)*asp,dy=(py-cy)*1.35,rot=dx*ca+dy*sa,ort=-dx*sa+dy*ca;
  h+=.5*Math.exp(-(rot*rot/.09+ort*ort/.022));h+=.22*px;F[j*gw+i]=h}
 let mn=1e9,mx=-1e9;for(const v of F){if(v<mn)mn=v;if(v>mx)mx=v}
 const NL=34;
 x.lineCap="round";
 for(let L=0;L<NL;L++){
  const lv=mn+(mx-mn)*(.06+.9*L/(NL-1)),t=L/(NL-1),hot=t>=.66,segs=[];
  for(let j=0;j<gh-1;j++)for(let i=0;i<gw-1;i++){
   const a=F[j*gw+i],b=F[j*gw+i+1],cc=F[(j+1)*gw+i+1],dd=F[(j+1)*gw+i];
   const k=(a>lv?8:0)|(b>lv?4:0)|(cc>lv?2:0)|(dd>lv?1:0),s=ST[k];if(!s)continue;
   const P=e=>{const X=i*CS,Y=j*CS;
    if(e===0)return[X+CS*(lv-a)/(b-a),Y];if(e===1)return[X+CS,Y+CS*(lv-b)/(cc-b)];
    if(e===2)return[X+CS*(lv-dd)/(cc-dd),Y+CS];return[X,Y+CS*(lv-a)/(dd-a)]};
   for(const[e1,e2]of s)segs.push([P(e1),P(e2)])}
  for(const[p,q]of segs){
   const fade=opt.fade(p[0],p[1],hot);
   x.beginPath();x.moveTo(p[0],p[1]);x.lineTo(q[0],q[1]);
   if(hot){const u=(t-.66)/.34,[r,g,b]=ramp(u);x.strokeStyle=`rgba(${r},${g},${b},${(.55+.4*u)*fade})`;x.lineWidth=1.7}
   else{const g=Math.round(70+60*t);x.strokeStyle=`rgba(${g-8},${g+4},${g+16},${(.28+.35*t)*fade})`;x.lineWidth=1.1}
   x.stroke()}}
 // fine grain: each pixel black or white with equal chance, so it adds texture without lifting the base
 const gc=document.createElement("canvas");gc.width=W;gc.height=H;const gx=gc.getContext("2d"),im=gx.createImageData(W,H),r=mulberry(7);
 for(let i=0;i<W*H;i++){const v=r()<.5?0:255;im.data[i*4]=v;im.data[i*4+1]=v;im.data[i*4+2]=v;im.data[i*4+3]=9}
 gx.putImageData(im,0,0);x.drawImage(gc,0,0,W,H);
}
const smooth=(a,b,t)=>{t=Math.min(1,Math.max(0,(t-a)/(b-a)));return t*t*(3-2*t)};
// the Share card's terrain: the ridge kept in the right half, clear of the text; the grey lines fade toward the left
const cardTerrain=c=>drawTerrain(c,1200,630,1,{ridge:[.79,.09,.38,.24],fade:(px,py,hot)=>hot?1:.22+.78*smooth(380,820,px)});
// the locked screen's backdrop, full size: the ridge toward the lower right, lines quiet toward the middle and at half strength
function lockTerrain(c){
 const W=c.clientWidth,H=c.clientHeight;
 drawTerrain(c,W,H,2,{ridge:[.82,.08,.70,.14],fade:(px,py)=>(.15+.85*smooth(.55,1.25,Math.hypot((px-W/2)/(W*.30),(py-H*.46)/(H*.30))))*.5});
}
function drawBench(c,d){
 const W=1200,H=630,x=c.getContext("2d");
 cardTerrain(c);
 const L=72;
 if(d.markImg)x.drawImage(d.markImg,L,63,65,62);
 x.fillStyle="#E9ECEE";x.textBaseline="alphabetic";
 x.font='700 66px Geist';x.fillText("Xolotl",L+92,118);
 x.font='500 36px Geist';x.fillStyle="#E9ECEE";x.fillText(d.model,L,196);
 x.font='500 22px Geist';x.fillStyle="#A7B0B8";if(d.gpu)x.fillText(d.gpu,L,232);
 const n=(v,dp)=>v==null?"-":v.toLocaleString("en-US",{minimumFractionDigits:dp,maximumFractionDigits:dp});
 const rows=[["conv","Conversation"],["struct","Structured JSON"],["prose","Prose"],["prefill","Prefill (16K)"]];
 rows.forEach(([id,label],i)=>{
  const r=d.bench.rows[id],y=318+i*56;if(!r)return;
  // one size per row: label, the number right-aligned in one column, the unit
  x.font='500 24px Geist';x.fillStyle="#A7B0B8";x.fillText(label,L,y);
  x.font='500 24px "Geist Mono"';x.fillStyle="#E9ECEE";x.textAlign="right";x.fillText(n(r.tps,id==="prefill"?0:1),L+390,y);x.textAlign="left";
  x.font='400 24px "Geist Mono"';x.fillStyle="#7E8993";x.fillText("tok/s",L+404,y);});
 x.fillStyle="rgba(46,56,66,.9)";x.fillRect(L,560,W-2*L,1);
 x.font='400 16px "Geist Mono"';x.fillStyle="#7E8993";x.fillText(d.build?`${d.date}  \u00b7  ${d.build}`:d.date,L,592);
 x.textAlign="right";x.fillText("github.com/Indras-Mirror/Xolotl",W-L,592);x.textAlign="left";
}

function drawBest(c,d){
 const W=1200,H=630,x=c.getContext("2d");
 cardTerrain(c);
 // text (left zone)
 const L=72;
 if(d.markImg)x.drawImage(d.markImg,L,63,65,62);
 x.fillStyle="#E9ECEE";x.textBaseline="alphabetic";
 x.font='700 66px Geist';x.fillText("Xolotl",L+92,118);x.fillStyle="#E9ECEE";
 x.font='500 40px Geist';x.fillStyle="#E9ECEE";x.fillText(d.model,L,214);
 const stat=(sx,label,val)=>{x.font='500 13px "Geist Mono"';x.fillStyle="#7E8993";x.fillText(label.toUpperCase().split("").join(String.fromCharCode(8202)),sx,318);
  x.font='500 84px "Geist Mono"';x.fillStyle="#E9ECEE";x.fillText(val,sx,398);
  const w=x.measureText(val).width;x.font='400 18px "Geist Mono"';x.fillStyle="#7E8993";x.fillText("tok/s",sx+w+12,398)};
 stat(L,"Best decode",d.dec == null ? "-" : d.dec.toLocaleString("en-US"));
 stat(L+450,"Best prefill",d.pre == null ? "-" : d.pre.toLocaleString("en-US"));
 x.font='500 24px Geist';x.fillStyle="#A7B0B8";if(d.gpu)x.fillText(d.gpu,L,488);
 x.font='400 18px "Geist Mono"';x.fillStyle="#7E8993";if(d.cpu)x.fillText(d.cpu,L,522);
 x.fillStyle="rgba(46,56,66,.9)";x.fillRect(L,560,W-2*L,1);
 x.font='400 16px "Geist Mono"';x.fillStyle="#7E8993";x.fillText(d.build?`${d.date}  \u00b7  ${d.build}`:d.date,L,592);
 x.textAlign="right";x.fillText("github.com/Indras-Mirror/Xolotl",W-L,592);x.textAlign="left";
}

/* The playful Bench card, the Switch style button's other look: Salty on a trading card, one of six poses at random. Xolotl colours
   only, edge to edge. A pose's x, y, w, h place its picture in a 406 x 494 window: each is scaled so Salty's body is the same size. */
const POSES = {
 wave: { name: "Spark Wave", at: [12, 25, 389, 392], flavor: "Waves hello, then answers before you finish typing." },
 hex: { name: "Hex Conjurer", at: [24, 81, 369, 341], flavor: "Conjures a token from every hexagon of xolotl." },
 focus: { name: "Deep Focus", at: [54, 67, 313, 362], flavor: "Breathes in. Reads 16K tokens. Breathes out." },
 rune: { name: "Rune Reader", at: [21, 64, 352, 408], flavor: "Reads a whole novel's worth of prompt before your coffee cools." },
 orbs: { name: "Orb Juggler", at: [13, 74, 373, 349], flavor: "Juggles JSON braces without dropping a single one." },
 overcharge: { name: "Overcharge", at: [44, 0, 326, 477], flavor: "Every lava crack running at full power." },
};
const ICONS = { conv: "M4 5h16v11H9l-5 4z", struct: "M9 4c-3 0-3 2-3 4s-2 4-2 4 2 2 2 4 0 4 3 4M15 4c3 0 3 2 3 4s2 4 2 4-2 2-2 4 0 4-3 4",
 prose: "M20 4C10 4 6 10 5 19M20 4c0 6-4 10-10 11M5 19l3-3", prefill: "M13 2 4 14h7l-1 8 9-12h-7z" };
// spaced capitals: hair spaces between the letters, as the Best card's labels do
const spaced = s => s.toUpperCase().split("").join(String.fromCharCode(8202));
// the largest size up to px at which text fits in w
function fit(x, text, weight, px, family, w) { for (; px > 12; px--) { x.font = `${weight} ${px}px ${family}`; if (x.measureText(text).width <= w) break; } }
function drawSalty(c, d) {
 const W = 1200, H = 630, x = c.getContext("2d"), p = POSES[d.pose];
 x.fillStyle = "#12161A"; x.fillRect(0, 0, W, H);
 // one seamless ground: an ember glow behind Salty that fades out toward the text, faint rays from the same place
 const cx = 970, cy = 285;
 let g = x.createRadialGradient(cx, cy, 0, cx, cy, 640);
 [[0, "rgba(242,102,43,.95)"], [.22, "rgba(184,64,26,.75)"], [.5, "rgba(58,26,16,.55)"], [1, "rgba(18,22,26,0)"]].forEach(([o, col]) => g.addColorStop(o, col));
 x.fillStyle = g; x.fillRect(0, 0, W, H);
 g = x.createRadialGradient(cx, cy, 0, cx, cy, 700); g.addColorStop(0, "rgba(255,241,214,.10)"); g.addColorStop(1, "rgba(255,241,214,0)"); x.fillStyle = g;
 for (let a = 0; a < 360; a += 15) { const r0 = a * Math.PI / 180, r1 = r0 + Math.PI / 36;
  x.beginPath(); x.moveTo(cx, cy); x.lineTo(cx + 1400 * Math.cos(r0), cy + 1400 * Math.sin(r0)); x.lineTo(cx + 1400 * Math.cos(r1), cy + 1400 * Math.sin(r1)); x.fill(); }
 // sparks scattered over the card, brighter near Salty
 x.save();
 const rnd = mulberry(0x5a17 + d.pose.length * 977), star = (sx, sy, r, col) => { x.fillStyle = col; x.beginPath(); x.moveTo(sx, sy - r);
  x.quadraticCurveTo(sx, sy, sx + r, sy); x.quadraticCurveTo(sx, sy, sx, sy + r); x.quadraticCurveTo(sx, sy, sx - r, sy); x.quadraticCurveTo(sx, sy, sx, sy - r); x.fill(); };
 for (let i = 0; i < 26; i++) { const sx = 20 + rnd() * 1160, sy = 20 + rnd() * 590, near = Math.max(0, 1 - Math.hypot(sx - cx, sy - cy) / 700);
  if (rnd() < .4 && sx > 700) star(sx, sy, 4 + rnd() * 6, `rgba(255,197,102,${.22 + .45 * near})`);
  else { x.fillStyle = `rgba(255,181,71,${.2 + .4 * near})`; x.beginPath(); x.arc(sx, sy, 1 + rnd() * 1.8, 0, Math.PI * 2); x.fill(); } }
 x.restore();
 // Salty: a pose's place is given in a 406 x 494 window, here scaled by S about that window's middle
 const S = 1.15, ox = cx - 203 * S, oy = 286 - 247 * S;
 if (d.saltyImg) x.drawImage(d.saltyImg, ox + p.at[0] * S, oy + p.at[1] * S, p.at[2] * S, p.at[3] * S);
 // the pose's name, a badge in the corner
 x.font = '700 13px Geist'; const nm = spaced(p.name), nw = x.measureText(nm).width;
 x.fillStyle = "rgba(9,11,13,.7)"; x.beginPath(); x.roundRect(W - 24 - nw - 18, 24, nw + 18, 25, 6); x.fill();
 x.fillStyle = "#FFF1D6"; x.textBaseline = "alphabetic"; x.fillText(nm, W - 24 - nw - 9, 41);
 // the side: the cards as a small label over the model; a divider; the four results; a flavour line; the mark and name in the footer a flavour line, the footer
 const L = 72, R = 684;
 const hwText = [d.gpu, d.bench ? "" : d.cpu].filter(Boolean).join("  \u00b7  ");
 if (hwText) { const hw = hwText.split("").join(String.fromCharCode(8202)); fit(x, hw, 600, 17, "Geist", R - L); x.fillStyle = "#A7B0B8"; x.fillText(hw, L, 84); }
 fit(x, d.model, 700, 46, "Geist", R - L); x.fillStyle = "#E9ECEE"; x.fillText(d.model, L, 138);
 const [ver, commit] = String(d.build || "").split(" \u00b7 ");
 x.font = '400 19px Geist'; x.fillStyle = "#A7B0B8"; x.fillText(d.date, L, 172);
 // the divider, a spell's trail: a spark, then a glowing line that tapers out, with a few embers along it
 const DY = 204;
 x.save(); x.shadowColor = "#F2662B"; x.shadowBlur = 10;
 g = x.createLinearGradient(L + 14, 0, R, 0); g.addColorStop(0, "#FFC566"); g.addColorStop(.35, "#F2662B"); g.addColorStop(1, "rgba(242,102,43,0)"); x.fillStyle = g;
 x.beginPath(); x.moveTo(L + 14, DY - 1.5); x.lineTo(R, DY); x.lineTo(L + 14, DY + 1.5); x.closePath(); x.fill();
 x.fillStyle = "#FFE3A3"; x.beginPath(); x.moveTo(L + 6, DY - 9); x.quadraticCurveTo(L + 6, DY, L + 15, DY); x.quadraticCurveTo(L + 6, DY, L + 6, DY + 9);
 x.quadraticCurveTo(L + 6, DY, L - 3, DY); x.quadraticCurveTo(L + 6, DY, L + 6, DY - 9); x.fill();
 for (const [ex, ey, er, ea] of [[L + 120, DY - 6, 1.6, .9], [L + 230, DY + 5, 1.2, .7], [L + 360, DY - 5, 1.1, .5], [L + 470, DY + 4, .9, .35]]) { x.fillStyle = `rgba(255,197,102,${ea})`; x.beginPath(); x.arc(ex, ey, er, 0, Math.PI * 2); x.fill(); }
 x.restore();
 const n = (v, dp) => v == null ? "-" : v.toLocaleString("en-US", { minimumFractionDigits: dp, maximumFractionDigits: dp });
 if (d.bench) {
 [["conv", "Conversation"], ["struct", "Structured JSON"], ["prose", "Prose"], ["prefill", "Prefill (16K)"]].forEach(([id, label], i) => {
  const cy = 256 + i * 66, r = d.bench.rows[id];
  x.fillStyle = "#1E252B"; x.beginPath(); x.roundRect(L, cy - 22, 44, 44, 11); x.fill();
  x.save(); x.translate(L + 10, cy - 12); x.strokeStyle = "#FFB547"; x.lineWidth = 2; x.lineCap = "round"; x.lineJoin = "round"; x.stroke(new Path2D(ICONS[id])); x.restore();
  x.font = '600 22px Geist'; x.fillStyle = "#E9ECEE"; x.fillText(label, L + 60, cy + 8);
  x.font = '500 15px "Geist Mono"'; x.fillStyle = "#7E8993"; x.textAlign = "right"; x.fillText("tok/s", R, cy + 10); const uw = x.measureText("tok/s").width;
  x.font = '700 34px "Geist Mono"'; x.fillStyle = "#FFF1D6"; x.fillText(n(r && r.tps, id === "prefill" ? 0 : 1), R - uw - 8, cy + 10); x.textAlign = "left";
  x.strokeStyle = "#2a3138"; x.lineWidth = 1; x.setLineDash([4, 4]); x.beginPath(); x.moveTo(L, cy + 33.5); x.lineTo(R, cy + 33.5); x.stroke(); x.setLineDash([]); });
 } else {
  // the Best card: best decode and best prefill, each a big figure under a small label, with a dashed line between
  [["Best decode", d.dec], ["Best prefill", d.pre]].forEach(([label, v], i) => {
   const y = 262 + i * 128;
   x.font = '600 14px Geist'; x.fillStyle = "#7E8993"; x.fillText(spaced(label), L, y);
   const val = v == null ? "-" : v.toLocaleString("en-US");
   x.font = '700 68px "Geist Mono"'; x.fillStyle = "#FFF1D6"; x.fillText(val, L, y + 72); const w = x.measureText(val).width;
   x.font = '500 20px "Geist Mono"'; x.fillStyle = "#7E8993"; x.fillText("tok/s", L + w + 14, y + 72);
   if (!i) { x.strokeStyle = "#2a3138"; x.lineWidth = 1; x.setLineDash([4, 4]); x.beginPath(); x.moveTo(L, y + 98.5); x.lineTo(R, y + 98.5); x.stroke(); x.setLineDash([]); } });
 }
 x.font = 'italic 400 16px Geist'; x.fillStyle = "#A7B0B8"; x.fillText(`“${p.flavor}”`, L, 534, R - L);
 if (d.markImg) x.drawImage(d.markImg, L, 560, 32, 31);
 x.font = '700 30px Geist'; x.fillStyle = "#E9ECEE"; x.fillText("Xolotl", L + 44, 587);
 // the build beside the wordmark, small and dim, on its baseline
 if (d.build) { const vx = L + 44 + x.measureText("Xolotl").width + 14; x.font = '400 13px "Geist Mono"'; x.fillStyle = "#6B7682"; x.fillText(d.build, vx, 587); }
 // the site in the bottom-right corner, over the glow
 x.save(); x.textAlign = "right"; x.shadowColor = "rgba(0,0,0,.85)"; x.shadowBlur = 6; x.font = '400 15px "Geist Mono"'; x.fillStyle = "#E9ECEE";
 x.fillText("github.com/Indras-Mirror/Xolotl", W - 40, 587); x.restore();
}

const drawCard=(c,d)=>d.pose?drawSalty(c,d):d.bench?drawBench(c,d):drawBest(c,d);

const BTShare = (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const ICON = {
    copy: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`,
    check: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.5l3 3 6-7"/></svg>`,
    close: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`,
    down: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v7.5"/><path d="M4.8 7.2L8 10.4l3.2-3.2"/><path d="M3 13.5h10"/></svg>`,
    swap: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M2.5 5.5h10l-2.5-2.5"/><path d="M13.5 10.5h-10l2.5 2.5"/></svg>`,
  };
  let host = null, blob = null, timer = 0, returnTo = null, lastPose = "";
  const saltyImgs = {};

  // the mark without its tile, cropped to the columns
  async function markImage() {
    const svg = (await (await fetch("web/mark.svg")).text()).replace(/<rect[^>]*rx="14"[^>]*\/>/, "")
      .replace('viewBox="0 0 64 64" width="64" height="64"', 'viewBox="9.4 10.4 45.2 43.2" width="452" height="432"');
    const img = new Image();
    img.src = "data:image/svg+xml;base64," + btoa(svg);
    await img.decode();
    return img;
  }
  function setCopied(on) {
    const b = host && host.querySelector("#sh-copy");
    if (!b) return;
    b.innerHTML = (on ? ICON.check : ICON.copy) + `<span data-i18n="${on ? "topbar.copied" : "topbar.copyImage"}"></span>`;
    BTI18N.apply(b);
    clearTimeout(timer);
    if (on) timer = setTimeout(() => setCopied(false), 1500);
  }
  // the note under the card: a dictionary key, or none
  let noted = "";
  function note(key) { noted = key; const n = host && host.querySelector("#sh-note"); if (n) n.textContent = key ? t(key) : ""; }
  async function copyImage() {
    try {
      if (!(navigator.clipboard && window.ClipboardItem && blob)) throw new Error("no clipboard");
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      note(""); setCopied(true);
    } catch (e) { note("topbar.clipboardOff"); }
  }
  function close() {
    if (!host) return;
    clearTimeout(timer);
    host.remove(); host = null; blob = null;
    document.removeEventListener("keydown", onKey, true);
    if (returnTo && document.contains(returnTo)) returnTo.focus();
  }
  function onKey(e) { if (e.key === "Escape") { e.stopPropagation(); close(); } }

  async function open(d) {
    close();
    returnTo = document.activeElement;
    host = document.createElement("div");
    host.className = "scrim";
    noted = "";
    host.innerHTML = `<div class="shr" role="dialog" aria-modal="true" data-i18n-aria-label="${d.bench ? "topbar.bench" : "topbar.bestSession"}"><div class="cv"><canvas id="sh-card" width="1200" height="630"></canvas><div class="sc1"></div>`
      + `<button type="button" class="xb" id="sh-close" data-i18n-aria-label="topbar.close">${ICON.close}</button>`
      + `<div class="bs">${d.again?`<button type="button" class="btn q" id="sh-again" data-i18n="bench.again"></button>`:""}<button type="button" class="btn q" id="sh-style">${ICON.swap}<span data-i18n="topbar.switchStyle"></span></button><button type="button" class="btn" id="sh-copy">${ICON.copy}<span data-i18n="topbar.copyImage"></span></button>`
      + `<a class="btn q" id="sh-dl" download="xolotl-card.png" href="#">${ICON.down}<span data-i18n="topbar.download"></span></a></div></div><p class="note" id="sh-note" role="status"></p></div>`;
    BTI18N.apply(host);
    document.body.append(host);
    host.addEventListener("mousedown", e => { if (e.target === host) close(); });
    host.querySelector("#sh-close").onclick = close;
    host.querySelector("#sh-copy").onclick = copyImage;
    const again = host.querySelector("#sh-again");
    if (again) again.onclick = () => { close(); d.again(); };
    document.addEventListener("keydown", onKey, true);
    const dlg = host.querySelector(".shr"); dlg.tabIndex = -1; dlg.focus();
    const mine = host;
    await Promise.all(['800 20px Geist', '700 20px Geist', '600 20px Geist', '500 20px Geist', '700 20px "Geist Mono"', '500 20px "Geist Mono"', '400 20px "Geist Mono"'].map(f => document.fonts.load(f)));
    const markImg = await markImage().catch(() => null);
    if (host !== mine) return;
    const canvas = host.querySelector("#sh-card");
    const card = { bench: d.bench, dec: d.dec, pre: d.pre, model: d.model, gpu: d.gpu, cpu: d.cpu, build: d.build, date: new Date((d.bench && d.bench.at) || Date.now()).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" }), markImg };
    const name = "xolotl-" + (d.model || "card").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    const draw = () => {
      drawCard(canvas, card);
      blob = null;
      canvas.toBlob(b => {
        if (host !== mine || !b) return;
        blob = b;
        const a = host.querySelector("#sh-dl");
        if (a.href.startsWith("blob:")) URL.revokeObjectURL(a.href);
        a.href = URL.createObjectURL(b);
        a.download = name + (card.pose ? "-salty" : "") + ".png";
      }, "image/png");
    };
    draw();
    // Switch style: the serious card and Salty's, a new pose (not the last one) each time Salty comes up
    const style = host.querySelector("#sh-style");
    if (style) style.onclick = async () => {
      if (card.pose) { card.pose = null; draw(); return; }
      const keys = Object.keys(POSES).filter(k => k !== lastPose), k = keys[Math.floor(Math.random() * keys.length)];
      if (!saltyImgs[k]) { const img = new Image(); img.src = `web/salty-card-${k}.webp`; await img.decode().catch(() => null); saltyImgs[k] = img; }
      if (host !== mine) return;
      lastPose = k; card.pose = k; card.saltyImg = saltyImgs[k]; draw();
    };
  }
  // a language switch: the dialog's words are data-i18n (re-applied by BTI18N); the note under the card is redrawn from its key
  BTI18N.onChange(() => note(noted));
  return { open, close };
})();
