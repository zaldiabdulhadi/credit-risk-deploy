import { useState, useEffect } from "react";

const POPPINS = "https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap";

// ─── SCALER ────────────────────────────────────────────────────────────────
const SCALER_MEAN  = [43.560,0.494,2.025,10.788,5.096,0.247,0.241,0.251,9.200,0.176,0.167,0.173,0.161,0.154,14.851,0.315,9.951,580.359,0.297];
const SCALER_SCALE = [14.997,0.500,1.413,0.613,5.067,0.431,0.428,0.433,0.716,0.381,0.373,0.379,0.367,0.361,5.791,0.377,5.525,157.799,0.457];
const scale = X => X.map((v,i) => (v - SCALER_MEAN[i]) / SCALER_SCALE[i]);
const sigmoid = x => 1 / (1 + Math.exp(-x));

// ─── FEATURES ─────────────────────────────────────────────────────────────
function buildFeatures(f) {
  const eduOrd = { "High School":0, Associate:1, Bachelor:2, Master:3, Doctorate:4 }[f.education] ?? 2;
  return [
    parseFloat(f.age),
    f.gender === "male" ? 1 : 0,
    eduOrd,
    Math.log(parseFloat(f.income) || 1),
    parseFloat(f.empExp),
    f.homeOwnership === "OTHER"   ? 1 : 0,
    f.homeOwnership === "OWN"     ? 1 : 0,
    f.homeOwnership === "RENT"    ? 1 : 0,
    Math.log(parseFloat(f.loanAmount) || 1),
    f.loanIntent === "EDUCATION"       ? 1 : 0,
    f.loanIntent === "HOMEIMPROVEMENT" ? 1 : 0,
    f.loanIntent === "MEDICAL"         ? 1 : 0,
    f.loanIntent === "PERSONAL"        ? 1 : 0,
    f.loanIntent === "VENTURE"         ? 1 : 0,
    parseFloat(f.intRate),
    parseFloat(f.loanAmount) / parseFloat(f.income) || 0,
    parseFloat(f.credHistLen),
    parseFloat(f.creditScore),
    f.prevDefaults === "Yes" ? 1 : 0,
  ];
}

// ─── LOGISTIC REGRESSION ──────────────────────────────────────────────────
const LR_INT  = -1.4807159631419695;
const LR_COEF = [0.11205,0.10894,-0.01774,-0.11338,-0.07888,0.03957,-0.00379,-0.01335,0.17683,-0.06364,-0.11498,-0.08209,0.05297,-0.02558,0.42193,0.69212,-0.15131,-2.76734,0.80236];
function predictLR(X) {
  const Xs = scale(X);
  return sigmoid(LR_INT + Xs.reduce((s,v,i) => s + LR_COEF[i]*v, 0));
}

// ─── DECISION TREE ────────────────────────────────────────────────────────
const DT = {"l":false,"f":17,"th":526.5,"L":{"l":false,"f":17,"th":419.5,"L":{"l":false,"f":17,"th":347.5,"L":{"l":false,"f":0,"th":41.5,"L":{"l":false,"f":8,"th":9.738042,"L":{"l":true,"p":1.0},"R":{"l":true,"p":0.95}},"R":{"l":false,"f":4,"th":3.776901,"L":{"l":true,"p":0.9571},"R":{"l":true,"p":0.8333}}},"R":{"l":false,"f":15,"th":0.151866,"L":{"l":false,"f":14,"th":9.809466,"L":{"l":true,"p":0.4571},"R":{"l":true,"p":0.7692}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"p":0.8271},"R":{"l":true,"p":0.9828}}}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":15,"th":0.678687,"L":{"l":false,"f":4,"th":8.520484,"L":{"l":true,"p":0.4842},"R":{"l":true,"p":0.1489}},"R":{"l":true,"p":0.9259}},"R":{"l":false,"f":17,"th":462.5,"L":{"l":false,"f":0,"th":35.5,"L":{"l":true,"p":0.85},"R":{"l":true,"p":1.0}},"R":{"l":false,"f":15,"th":0.095679,"L":{"l":true,"p":0.4762},"R":{"l":true,"p":0.7727}}}}},"R":{"l":false,"f":17,"th":646.0,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":15,"th":0.740632,"L":{"l":false,"f":17,"th":556.5,"L":{"l":true,"p":0.2529},"R":{"l":true,"p":0.0815}},"R":{"l":true,"p":0.6111}},"R":{"l":false,"f":8,"th":9.290306,"L":{"l":false,"f":14,"th":18.792688,"L":{"l":true,"p":0.1429},"R":{"l":true,"p":0.5909}},"R":{"l":false,"f":3,"th":11.204202,"L":{"l":true,"p":0.7167},"R":{"l":true,"p":0.35}}}},"R":{"l":false,"f":15,"th":0.999883,"L":{"l":false,"f":17,"th":654.5,"L":{"l":true,"p":0.1282},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"p":0.0017},"R":{"l":true,"p":0.0293}}},"R":{"l":false,"f":14,"th":13.477676,"L":{"l":true,"p":0.0476},"R":{"l":true,"p":0.4286}}}}};
function trav(node, X) { return node.l ? node.p : X[node.f] <= node.th ? trav(node.L,X) : trav(node.R,X); }
const predictDT = X => trav(DT, X);

// ─── RANDOM FOREST ────────────────────────────────────────────────────────
const RF = [{"l":false,"f":14,"th":8.742211,"L":{"l":false,"f":17,"th":490.5,"L":{"l":false,"f":17,"th":387.0,"L":{"l":true,"p":0.86},"R":{"l":true,"p":0.4}},"R":{"l":false,"f":8,"th":9.578965,"L":{"l":false,"f":8,"th":8.55943,"L":{"l":true,"p":0.0893},"R":{"l":false,"f":0,"th":56.0,"L":{"l":true,"p":0.0},"R":{"l":true,"p":0.0364}}},"R":{"l":false,"f":4,"th":3.379069,"L":{"l":true,"p":0.0172},"R":{"l":true,"p":0.1875}}}},"R":{"l":false,"f":15,"th":1.129248,"L":{"l":false,"f":15,"th":0.177438,"L":{"l":false,"f":16,"th":4.5,"L":{"l":false,"f":3,"th":11.452738,"L":{"l":true,"p":0.3969},"R":{"l":true,"p":0.3111}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"p":0.2154},"R":{"l":true,"p":0.4214}}},"R":{"l":false,"f":17,"th":556.5,"L":{"l":false,"f":9,"th":0.5,"L":{"l":true,"p":0.8113},"R":{"l":true,"p":0.65}},"R":{"l":false,"f":14,"th":21.555585,"L":{"l":true,"p":0.1036},"R":{"l":true,"p":0.2098}}}},"R":{"l":true,"p":0.7324}}},{"l":false,"f":15,"th":1.083942,"L":{"l":false,"f":14,"th":8.757917,"L":{"l":false,"f":1,"th":0.5,"L":{"l":false,"f":17,"th":462.0,"L":{"l":true,"p":0.6522},"R":{"l":false,"f":4,"th":6.354057,"L":{"l":true,"p":0.0},"R":{"l":true,"p":0.1143}}},"R":{"l":false,"f":17,"th":557.5,"L":{"l":false,"f":14,"th":6.815215,"L":{"l":true,"p":0.8085},"R":{"l":true,"p":0.6731}},"R":{"l":false,"f":17,"th":678.0,"L":{"l":true,"p":0.0278},"R":{"l":true,"p":0.0}}}},"R":{"l":false,"f":17,"th":530.5,"L":{"l":false,"f":16,"th":17.5,"L":{"l":false,"f":17,"th":463.5,"L":{"l":true,"p":0.8581},"R":{"l":true,"p":0.5692}},"R":{"l":true,"p":0.6}},"R":{"l":false,"f":8,"th":9.472172,"L":{"l":false,"f":15,"th":0.259551,"L":{"l":true,"p":0.0376},"R":{"l":true,"p":0.1111}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"p":0.0764},"R":{"l":true,"p":0.3714}}}}},"R":{"l":true,"p":0.6494}},{"l":false,"f":5,"th":0.5,"L":{"l":false,"f":17,"th":487.5,"L":{"l":false,"f":4,"th":1.652645,"L":{"l":false,"f":3,"th":10.956746,"L":{"l":false,"f":15,"th":0.274321,"L":{"l":true,"p":0.6364},"R":{"l":true,"p":0.8983}},"R":{"l":true,"p":0.5467}},"R":{"l":false,"f":17,"th":400.5,"L":{"l":false,"f":17,"th":343.0,"L":{"l":true,"p":0.9806},"R":{"l":true,"p":0.873}},"R":{"l":false,"f":14,"th":12.139502,"L":{"l":true,"p":0.4762},"R":{"l":true,"p":0.8056}}}},"R":{"l":false,"f":8,"th":9.23104,"L":{"l":false,"f":17,"th":591.5,"L":{"l":false,"f":1,"th":0.5,"L":{"l":true,"p":0.2174},"R":{"l":true,"p":0.2619}},"R":{"l":false,"f":15,"th":0.131702,"L":{"l":true,"p":0.0},"R":{"l":true,"p":0.0541}}},"R":{"l":false,"f":8,"th":9.411983,"L":{"l":false,"f":17,"th":638.0,"L":{"l":true,"p":0.5652},"R":{"l":true,"p":0.0656}},"R":{"l":false,"f":17,"th":674.5,"L":{"l":true,"p":0.311},"R":{"l":true,"p":0.0289}}}}},"R":{"l":false,"f":0,"th":27.5,"L":{"l":false,"f":17,"th":591.5,"L":{"l":true,"p":0.6444},"R":{"l":true,"p":0.0185}},"R":{"l":false,"f":0,"th":52.5,"L":{"l":false,"f":8,"th":9.935948,"L":{"l":false,"f":3,"th":11.035836,"L":{"l":true,"p":0.4575},"R":{"l":true,"p":0.2273}},"R":{"l":true,"p":0.5926}},"R":{"l":false,"f":16,"th":7.5,"L":{"l":true,"p":0.4535},"R":{"l":false,"f":1,"th":0.5,"L":{"l":true,"p":0.2571},"R":{"l":true,"p":0.234}}}}}},{"l":false,"f":17,"th":525.5,"L":{"l":false,"f":17,"th":383.5,"L":{"l":false,"f":4,"th":3.961682,"L":{"l":false,"f":14,"th":13.101444,"L":{"l":true,"p":0.9054},"R":{"l":false,"f":2,"th":2.5,"L":{"l":true,"p":0.9697},"R":{"l":true,"p":0.9811}}},"R":{"l":false,"f":17,"th":344.5,"L":{"l":true,"p":0.9333},"R":{"l":true,"p":0.6562}}},"R":{"l":false,"f":4,"th":6.111168,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":16,"th":6.5,"L":{"l":true,"p":0.6744},"R":{"l":true,"p":0.5698}},"R":{"l":false,"f":14,"th":16.860007,"L":{"l":true,"p":0.75},"R":{"l":true,"p":1.0}}},"R":{"l":false,"f":0,"th":44.5,"L":{"l":false,"f":16,"th":10.5,"L":{"l":true,"p":0.4107},"R":{"l":true,"p":0.5}},"R":{"l":false,"f":17,"th":462.0,"L":{"l":true,"p":0.75},"R":{"l":true,"p":0.4423}}}}},"R":{"l":false,"f":8,"th":10.524752,"L":{"l":false,"f":17,"th":646.0,"L":{"l":false,"f":14,"th":23.383044,"L":{"l":false,"f":15,"th":0.311438,"L":{"l":true,"p":0.0954},"R":{"l":true,"p":0.3904}},"R":{"l":true,"p":0.4717}},"R":{"l":false,"f":2,"th":3.5,"L":{"l":false,"f":14,"th":18.060472,"L":{"l":true,"p":0.0061},"R":{"l":true,"p":0.0386}},"R":{"l":false,"f":16,"th":12.5,"L":{"l":true,"p":0.0189},"R":{"l":true,"p":0.1169}}}},"R":{"l":true,"p":0.4912}}},{"l":false,"f":4,"th":5.294733,"L":{"l":false,"f":14,"th":11.01383,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":15,"th":0.161914,"L":{"l":false,"f":4,"th":2.558405,"L":{"l":true,"p":0.2154},"R":{"l":true,"p":0.0645}},"R":{"l":false,"f":0,"th":29.5,"L":{"l":true,"p":0.4906},"R":{"l":true,"p":0.1942}}},"R":{"l":false,"f":2,"th":1.5,"L":{"l":true,"p":0.3962},"R":{"l":true,"p":0.5}}},"R":{"l":false,"f":16,"th":1.5,"L":{"l":true,"p":0.6508},"R":{"l":false,"f":3,"th":10.961261,"L":{"l":false,"f":3,"th":10.88885,"L":{"l":true,"p":0.433},"R":{"l":true,"p":0.6607}},"R":{"l":false,"f":3,"th":11.477347,"L":{"l":true,"p":0.276},"R":{"l":true,"p":0.4351}}}}},"R":{"l":false,"f":6,"th":0.5,"L":{"l":false,"f":5,"th":0.5,"L":{"l":false,"f":17,"th":570.0,"L":{"l":false,"f":17,"th":436.0,"L":{"l":true,"p":0.8306},"R":{"l":true,"p":0.4803}},"R":{"l":false,"f":4,"th":10.999707,"L":{"l":true,"p":0.0471},"R":{"l":true,"p":0.1463}}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":4,"th":8.227334,"L":{"l":true,"p":0.1961},"R":{"l":true,"p":0.1333}},"R":{"l":true,"p":0.5283}}},"R":{"l":false,"f":8,"th":9.309996,"L":{"l":false,"f":17,"th":535.5,"L":{"l":true,"p":0.4681},"R":{"l":true,"p":0.0122}},"R":{"l":true,"p":0.4235}}}},{"l":false,"f":15,"th":0.701418,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":17,"th":525.5,"L":{"l":false,"f":14,"th":9.744661,"L":{"l":false,"f":15,"th":0.165161,"L":{"l":true,"p":0.32},"R":{"l":true,"p":0.3944}},"R":{"l":false,"f":15,"th":0.176709,"L":{"l":true,"p":0.6413},"R":{"l":true,"p":0.7991}}},"R":{"l":false,"f":3,"th":11.351334,"L":{"l":false,"f":10,"th":0.5,"L":{"l":true,"p":0.0666},"R":{"l":true,"p":0.0}},"R":{"l":false,"f":15,"th":0.084937,"L":{"l":true,"p":0.0},"R":{"l":true,"p":0.0294}}}},"R":{"l":false,"f":17,"th":587.5,"L":{"l":false,"f":8,"th":9.195002,"L":{"l":false,"f":7,"th":0.5,"L":{"l":true,"p":0.6884},"R":{"l":true,"p":0.8367}},"R":{"l":false,"f":15,"th":0.398105,"L":{"l":true,"p":0.9266},"R":{"l":true,"p":0.7955}}},"R":{"l":false,"f":8,"th":9.278815,"L":{"l":false,"f":14,"th":19.233309,"L":{"l":true,"p":0.0081},"R":{"l":true,"p":0.0638}},"R":{"l":false,"f":17,"th":697.5,"L":{"l":true,"p":0.4681},"R":{"l":true,"p":0.0714}}}}},"R":{"l":false,"f":17,"th":636.5,"L":{"l":false,"f":17,"th":552.0,"L":{"l":true,"p":0.9891},"R":{"l":true,"p":0.66}},"R":{"l":true,"p":0.2297}}}];
const predictRF = X => { const p = RF.map(t=>trav(t,X)); return p.reduce((s,v)=>s+v,0)/p.length; };

// ─── GRADIENT BOOSTING ────────────────────────────────────────────────────
const GB_LR=0.1, GB_INIT=-0.6190392084062235;
const GB=[{"l":false,"f":17,"th":526.5,"L":{"l":false,"f":17,"th":419.5,"L":{"l":false,"f":17,"th":347.5,"L":{"l":true,"v":2.615385},"R":{"l":true,"v":1.97513}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":0.532688},"R":{"l":true,"v":1.933429}}},"R":{"l":false,"f":17,"th":646.0,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.800268},"R":{"l":true,"v":0.436778}},"R":{"l":false,"f":15,"th":0.999883,"L":{"l":true,"v":-1.47278},"R":{"l":true,"v":-0.491889}}}},{"l":false,"f":17,"th":526.5,"L":{"l":false,"f":17,"th":463.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":1.511683},"R":{"l":true,"v":2.276116}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":0.153442},"R":{"l":true,"v":1.300076}}},"R":{"l":false,"f":17,"th":654.5,"L":{"l":false,"f":15,"th":0.278402,"L":{"l":true,"v":-0.878621},"R":{"l":true,"v":0.28783}},"R":{"l":false,"f":3,"th":8.85268,"L":{"l":true,"v":2.950778},"R":{"l":true,"v":-1.382322}}}},{"l":false,"f":17,"th":526.5,"L":{"l":false,"f":17,"th":419.5,"L":{"l":false,"f":15,"th":0.156051,"L":{"l":true,"v":1.313473},"R":{"l":true,"v":1.879355}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":0.391008},"R":{"l":true,"v":1.440568}}},"R":{"l":false,"f":17,"th":597.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.491993},"R":{"l":true,"v":0.731676}},"R":{"l":false,"f":15,"th":1.139037,"L":{"l":true,"v":-1.211392},"R":{"l":true,"v":0.47034}}}},{"l":false,"f":17,"th":554.5,"L":{"l":false,"f":17,"th":463.5,"L":{"l":false,"f":14,"th":9.915606,"L":{"l":true,"v":0.85837},"R":{"l":true,"v":1.539305}},"R":{"l":false,"f":15,"th":0.69322,"L":{"l":true,"v":0.181838},"R":{"l":true,"v":2.049853}}},"R":{"l":false,"f":15,"th":1.131465,"L":{"l":false,"f":17,"th":654.5,"L":{"l":true,"v":-0.60401},"R":{"l":true,"v":-1.292937}},"R":{"l":false,"f":17,"th":664.5,"L":{"l":true,"v":2.059093},"R":{"l":true,"v":-0.334268}}}},{"l":false,"f":17,"th":554.5,"L":{"l":false,"f":17,"th":463.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":1.030176},"R":{"l":true,"v":1.672982}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.019772},"R":{"l":true,"v":0.94726}}},"R":{"l":false,"f":15,"th":1.498535,"L":{"l":false,"f":17,"th":654.5,"L":{"l":true,"v":-0.531851},"R":{"l":true,"v":-1.224639}},"R":{"l":false,"f":17,"th":742.5,"L":{"l":true,"v":2.068592},"R":{"l":true,"v":-0.675511}}}},{"l":false,"f":17,"th":526.5,"L":{"l":false,"f":17,"th":400.5,"L":{"l":false,"f":15,"th":0.156051,"L":{"l":true,"v":1.029968},"R":{"l":true,"v":1.507077}},"R":{"l":false,"f":15,"th":0.69322,"L":{"l":true,"v":0.437582},"R":{"l":true,"v":1.817575}}},"R":{"l":false,"f":17,"th":646.0,"L":{"l":false,"f":15,"th":0.448553,"L":{"l":true,"v":-0.562908},"R":{"l":true,"v":0.663558}},"R":{"l":false,"f":3,"th":8.85268,"L":{"l":true,"v":2.606126},"R":{"l":true,"v":-1.15331}}}},{"l":false,"f":17,"th":554.5,"L":{"l":false,"f":17,"th":463.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":0.83531},"R":{"l":true,"v":1.456281}},"R":{"l":false,"f":15,"th":0.69322,"L":{"l":true,"v":0.115621},"R":{"l":true,"v":1.582141}}},"R":{"l":false,"f":15,"th":1.131465,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-1.089358},"R":{"l":true,"v":-0.443286}},"R":{"l":false,"f":2,"th":3.5,"L":{"l":true,"v":0.166578},"R":{"l":true,"v":2.638349}}}},{"l":false,"f":17,"th":555.5,"L":{"l":false,"f":17,"th":400.5,"L":{"l":false,"f":17,"th":347.5,"L":{"l":true,"v":1.389449},"R":{"l":true,"v":0.905209}},"R":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":0.126864},"R":{"l":true,"v":0.982824}}},"R":{"l":false,"f":17,"th":674.5,"L":{"l":false,"f":15,"th":0.741931,"L":{"l":true,"v":-0.554541},"R":{"l":true,"v":1.047335}},"R":{"l":false,"f":15,"th":3.851586,"L":{"l":true,"v":-1.143873},"R":{"l":true,"v":3.609288}}}},{"l":false,"f":17,"th":489.5,"L":{"l":false,"f":17,"th":347.5,"L":{"l":false,"f":3,"th":12.289774,"L":{"l":true,"v":1.320765},"R":{"l":true,"v":-2.661026}},"R":{"l":false,"f":15,"th":0.114858,"L":{"l":true,"v":0.092298},"R":{"l":true,"v":0.828576}}},"R":{"l":false,"f":17,"th":597.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.299389},"R":{"l":true,"v":0.714808}},"R":{"l":false,"f":8,"th":10.655576,"L":{"l":true,"v":-0.929566},"R":{"l":true,"v":1.124104}}}},{"l":false,"f":17,"th":474.5,"L":{"l":false,"f":14,"th":9.915606,"L":{"l":false,"f":17,"th":358.5,"L":{"l":true,"v":1.263181},"R":{"l":true,"v":-0.055519}},"R":{"l":false,"f":15,"th":0.112917,"L":{"l":true,"v":0.570567},"R":{"l":true,"v":1.094104}}},"R":{"l":false,"f":17,"th":654.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.390355},"R":{"l":true,"v":0.564481}},"R":{"l":false,"f":3,"th":9.404491,"L":{"l":true,"v":0.702607},"R":{"l":true,"v":-1.078998}}}},{"l":false,"f":17,"th":555.5,"L":{"l":false,"f":17,"th":419.5,"L":{"l":false,"f":14,"th":5.386195,"L":{"l":true,"v":-0.66119},"R":{"l":true,"v":0.900729}},"R":{"l":false,"f":15,"th":0.700599,"L":{"l":true,"v":0.12954},"R":{"l":true,"v":1.450507}}},"R":{"l":false,"f":15,"th":1.080321,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.965214},"R":{"l":true,"v":-0.273704}},"R":{"l":false,"f":2,"th":3.5,"L":{"l":true,"v":0.148474},"R":{"l":true,"v":2.327874}}}},{"l":false,"f":17,"th":474.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":8,"th":9.099817,"L":{"l":true,"v":0.086123},"R":{"l":true,"v":0.796294}},"R":{"l":false,"f":14,"th":5.348125,"L":{"l":true,"v":-2.443371},"R":{"l":true,"v":1.191099}}},"R":{"l":false,"f":17,"th":654.5,"L":{"l":false,"f":15,"th":0.701418,"L":{"l":true,"v":-0.18646},"R":{"l":true,"v":1.07843}},"R":{"l":false,"f":8,"th":10.655576,"L":{"l":true,"v":-1.029583},"R":{"l":true,"v":1.080727}}}},{"l":false,"f":17,"th":555.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":17,"th":344.5,"L":{"l":true,"v":1.071317},"R":{"l":true,"v":0.110076}},"R":{"l":false,"f":14,"th":5.340039,"L":{"l":true,"v":-2.170901},"R":{"l":true,"v":0.927411}}},"R":{"l":false,"f":15,"th":0.449655,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-1.004155},"R":{"l":true,"v":-0.374772}},"R":{"l":false,"f":17,"th":675.5,"L":{"l":true,"v":0.561517},"R":{"l":true,"v":-0.828997}}}},{"l":false,"f":17,"th":474.5,"L":{"l":false,"f":14,"th":9.915606,"L":{"l":false,"f":17,"th":358.5,"L":{"l":true,"v":1.065922},"R":{"l":true,"v":-0.17627}},"R":{"l":false,"f":3,"th":11.131543,"L":{"l":true,"v":0.90325},"R":{"l":true,"v":0.394672}}},"R":{"l":false,"f":17,"th":654.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.313686},"R":{"l":true,"v":0.488194}},"R":{"l":false,"f":3,"th":8.85268,"L":{"l":true,"v":2.226046},"R":{"l":true,"v":-0.963589}}}},{"l":false,"f":17,"th":474.5,"L":{"l":false,"f":14,"th":9.780896,"L":{"l":false,"f":15,"th":0.156678,"L":{"l":true,"v":-0.485748},"R":{"l":true,"v":0.526026}},"R":{"l":false,"f":16,"th":17.5,"L":{"l":true,"v":0.7593},"R":{"l":true,"v":0.063881}}},"R":{"l":false,"f":15,"th":0.701418,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.668674},"R":{"l":true,"v":-0.031042}},"R":{"l":false,"f":17,"th":677.0,"L":{"l":true,"v":0.926849},"R":{"l":true,"v":-0.523059}}}},{"l":false,"f":17,"th":555.5,"L":{"l":false,"f":8,"th":9.128306,"L":{"l":false,"f":17,"th":340.5,"L":{"l":true,"v":1.022846},"R":{"l":true,"v":-0.034441}},"R":{"l":false,"f":5,"th":0.5,"L":{"l":true,"v":0.487659},"R":{"l":true,"v":1.036465}}},"R":{"l":false,"f":15,"th":1.080321,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.837705},"R":{"l":true,"v":-0.159732}},"R":{"l":false,"f":2,"th":3.5,"L":{"l":true,"v":0.167296},"R":{"l":true,"v":2.133287}}}},{"l":false,"f":17,"th":594.5,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":14,"th":9.784365,"L":{"l":true,"v":-0.368278},"R":{"l":true,"v":0.287069}},"R":{"l":false,"f":14,"th":5.340039,"L":{"l":true,"v":-1.934267},"R":{"l":true,"v":0.738573}}},"R":{"l":false,"f":8,"th":10.655576,"L":{"l":false,"f":15,"th":0.278402,"L":{"l":true,"v":-0.942333},"R":{"l":true,"v":-0.337068}},"R":{"l":false,"f":15,"th":0.921281,"L":{"l":true,"v":-1.231528},"R":{"l":true,"v":1.837484}}}},{"l":false,"f":17,"th":474.5,"L":{"l":false,"f":3,"th":11.139748,"L":{"l":false,"f":4,"th":25.007793,"L":{"l":true,"v":0.641712},"R":{"l":true,"v":-1.81803}},"R":{"l":false,"f":3,"th":11.167832,"L":{"l":true,"v":-1.493097},"R":{"l":true,"v":0.171968}}},"R":{"l":false,"f":17,"th":674.5,"L":{"l":false,"f":15,"th":0.258194,"L":{"l":true,"v":-0.328328},"R":{"l":true,"v":0.362339}},"R":{"l":false,"f":15,"th":3.851586,"L":{"l":true,"v":-0.947508},"R":{"l":true,"v":2.651699}}}},{"l":false,"f":17,"th":596.0,"L":{"l":false,"f":18,"th":0.5,"L":{"l":false,"f":17,"th":344.5,"L":{"l":true,"v":0.878071},"R":{"l":true,"v":-0.037343}},"R":{"l":false,"f":15,"th":0.06161,"L":{"l":true,"v":-0.261839},"R":{"l":true,"v":0.779203}}},"R":{"l":false,"f":8,"th":10.655576,"L":{"l":false,"f":15,"th":0.200522,"L":{"l":true,"v":-0.95859},"R":{"l":true,"v":-0.381902}},"R":{"l":false,"f":8,"th":10.678779,"L":{"l":true,"v":5.058348},"R":{"l":true,"v":0.576268}}}},{"l":false,"f":17,"th":419.5,"L":{"l":false,"f":8,"th":9.361004,"L":{"l":false,"f":14,"th":9.916391,"L":{"l":true,"v":-0.233503},"R":{"l":true,"v":0.551511}},"R":{"l":false,"f":0,"th":66.5,"L":{"l":true,"v":0.984993},"R":{"l":true,"v":-0.790709}}},"R":{"l":false,"f":15,"th":0.701418,"L":{"l":false,"f":18,"th":0.5,"L":{"l":true,"v":-0.48189},"R":{"l":true,"v":0.126114}},"R":{"l":false,"f":17,"th":677.0,"L":{"l":true,"v":0.830275},"R":{"l":true,"v":-0.426146}}}}];
function travGB(n,X){return n.l?n.v:X[n.f]<=n.th?travGB(n.L,X):travGB(n.R,X);}
function predictGB(X){let lo=GB_INIT;GB.forEach(t=>{lo+=GB_LR*travGB(t,X);});return sigmoid(lo);}

// ─── NAIVE BAYES ──────────────────────────────────────────────────────────
const NB_PRIOR=[0.65,0.35];
const NB_THETA=[[-0.02365,-0.02039,0.00454,0.06380,0.02327,-0.00810,0.02144,0.00251,-0.05658,0.01128,0.00688,0.00610,-0.02076,0.00976,-0.06554,-0.10349,0.03419,0.49033,-0.12969],[0.04392,0.03786,-0.00843,-0.11848,-0.04322,0.01504,-0.03981,-0.00467,0.10508,-0.02095,-0.01278,-0.01132,0.03856,-0.01813,0.12172,0.19219,-0.06350,-0.91061,0.24084]];
const NB_VAR=[[0.9934,0.9991,1.0127,0.9691,1.0607,0.9904,1.0255,1.0029,0.9436,1.0191,1.0123,1.0105,0.9612,1.0186,1.0124,0.5091,1.0043,0.6350,0.8680],[1.0092,0.9995,0.9763,1.0358,0.8844,1.0174,0.9502,0.9946,1.0878,0.9639,0.9770,0.9803,1.0697,0.9649,0.9542,1.8549,0.9857,0.4022,1.1559]];
function predictNB(X){
  const Xs=scale(X);
  const lps=NB_PRIOR.map((pr,c)=>{
    let lp=Math.log(pr);
    Xs.forEach((x,i)=>{const mu=NB_THETA[c][i],v=NB_VAR[c][i];lp+=-0.5*Math.log(2*Math.PI*v)-((x-mu)**2)/(2*v);});
    return lp;
  });
  const mx=Math.max(...lps),ex=lps.map(l=>Math.exp(l-mx)),s=ex.reduce((a,b)=>a+b,0);
  return ex[1]/s;
}

// ─── KNN ──────────────────────────────────────────────────────────────────
const KNN_K=9;
const KNN_X=[[-1.371,-0.988,-0.726,-0.746,-0.998,-0.573,-0.563,1.728,-0.594,-0.462,-0.447,-0.458,-0.438,-0.427,-1.335,-0.275,-0.353,-1.631,-0.650],[-0.838,-0.988,1.398,0.523,-0.016,1.746,1.775,-0.579,0.001,-0.462,-0.447,-0.458,-0.438,-0.427,-1.151,-0.440,-1.258,1.113,-0.650],[0.629,-0.988,-0.726,0.338,1.061,1.746,-0.563,-0.579,-2.394,-0.462,2.236,-0.458,-0.438,-0.427,1.145,-0.755,-0.353,-0.478,-0.650],[-1.238,-0.988,-0.018,-0.832,-0.377,-0.573,-0.563,-0.579,0.625,-0.462,-0.447,-0.458,-0.438,-0.427,0.600,0.576,0.552,-1.650,1.538],[1.563,-0.988,-0.726,-0.095,-0.720,-0.573,1.775,-0.579,1.130,-0.462,-0.447,-0.458,-0.438,-0.427,0.984,0.456,-1.077,-1.301,1.538],[1.163,-0.988,0.690,0.277,-0.885,-0.573,-0.563,1.728,0.412,-0.462,-0.447,-0.458,-0.438,-0.427,-0.188,-0.220,-0.353,-0.649,-0.650],[0.296,1.012,-1.433,0.659,0.327,1.746,1.775,-0.579,-0.503,-0.462,-0.447,-0.458,2.284,-0.427,-1.002,-0.581,-0.715,-0.395,1.538],[-0.971,-0.988,-1.433,-1.268,-0.810,-0.573,-0.563,-0.579,0.533,-0.462,-0.447,-0.458,-0.438,-0.427,-1.318,0.891,0.914,-0.395,1.538],[1.230,1.012,-0.018,0.379,-0.984,-0.573,-0.563,1.728,1.271,2.165,-0.447,-0.458,-0.438,-0.427,-1.377,0.234,1.095,1.075,-0.650],[0.829,1.012,-1.433,-1.615,-0.931,-0.573,-0.563,1.728,-2.155,-0.462,-0.447,-0.458,-0.438,-0.427,1.490,-0.522,1.457,1.468,-0.650],[-0.838,-0.988,1.398,0.920,-0.643,-0.573,1.775,-0.579,0.833,-0.462,-0.447,-0.458,-0.438,-0.427,0.450,-0.274,-1.258,-0.009,-0.650],[-0.437,1.012,0.690,0.658,-0.902,1.746,-0.563,-0.579,-0.784,-0.462,-0.447,-0.458,-0.438,-0.427,-0.732,-0.627,-1.620,0.758,-0.650],[-0.704,1.012,-1.433,-0.210,-0.993,-0.573,-0.563,1.728,0.602,2.165,-0.447,-0.458,-0.438,-0.427,0.939,0.114,1.276,0.074,-0.650],[0.563,1.012,-1.433,1.164,-0.653,-0.573,-0.563,-0.579,0.582,-0.462,-0.447,-0.458,-0.438,-0.427,-1.024,-0.431,-1.258,-1.029,-0.650],[1.230,-0.988,0.690,0.287,0.554,-0.573,-0.563,-0.579,0.488,2.165,2.236,-0.458,-0.438,-0.427,-0.267,-0.189,-1.620,-0.497,1.538],[1.230,1.012,0.690,0.683,-0.542,-0.573,-0.563,-0.579,0.858,-0.462,-0.447,-0.458,-0.438,-0.427,-0.409,-0.175,0.552,-1.244,1.538],[-0.104,1.012,1.398,-0.150,-0.438,-0.573,-0.563,-0.579,-0.007,-0.462,2.236,-0.458,-0.438,-0.427,-0.899,-0.243,-0.715,0.251,-0.650],[1.630,-0.988,-0.018,-0.176,1.658,-0.573,-0.563,1.728,2.309,-0.462,-0.447,2.184,-0.438,-0.427,-1.480,2.319,1.276,-0.801,1.538],[-0.571,1.012,-1.433,-1.663,0.343,-0.573,-0.563,-0.579,-1.378,2.165,-0.447,-0.458,-0.438,-0.427,-1.105,-0.275,0.371,0.752,1.538],[0.563,-0.988,1.398,-0.054,-0.066,-0.573,1.775,1.728,-0.704,2.165,-0.447,-0.458,2.284,-0.427,-0.149,-0.496,1.276,0.524,-0.650],[-0.771,-0.988,-1.433,0.409,-0.064,-0.573,-0.563,-0.579,0.166,2.165,-0.447,-0.458,-0.438,-0.427,0.843,-0.359,-0.715,0.308,-0.650],[0.296,1.012,-0.726,-0.592,-0.473,-0.573,-0.563,-0.579,-0.665,-0.462,-0.447,-0.458,-0.438,-0.427,0.554,-0.350,1.638,-0.889,1.538],[-0.904,-0.988,-0.018,-0.162,0.963,-0.573,-0.563,-0.579,-0.211,2.165,-0.447,2.184,-0.438,-0.427,1.400,-0.320,0.914,-0.630,-0.650],[1.363,1.012,0.690,0.451,-0.455,1.746,-0.563,-0.579,0.075,-0.462,-0.447,-0.458,-0.438,-0.427,-1.632,-0.400,-1.620,-0.218,-0.650],[0.229,1.012,1.398,0.496,0.183,1.746,1.775,-0.579,1.336,2.165,2.236,-0.458,-0.438,-0.427,0.868,0.208,-1.077,1.506,-0.650],[-0.171,1.012,1.398,-0.146,-0.372,1.746,-0.563,1.728,0.424,2.165,-0.447,-0.458,-0.438,-0.427,0.337,-0.031,-0.534,-1.542,-0.650],[-0.704,1.012,1.398,-0.363,-0.895,-0.573,-0.563,-0.579,0.855,-0.462,-0.447,-0.458,2.284,-0.427,-0.452,0.414,0.009,1.392,-0.650],[1.430,1.012,-0.726,0.270,-0.805,1.746,-0.563,-0.579,-1.092,-0.462,-0.447,-0.458,-0.438,-0.427,-0.098,-0.624,-0.715,0.847,-0.650],[0.896,1.012,-0.018,1.712,-0.751,-0.573,-0.563,-0.579,0.185,2.165,-0.447,-0.458,-0.438,-0.427,-1.468,-0.617,1.276,0.917,-0.650],[0.229,1.012,1.398,-0.042,1.363,-0.573,-0.563,1.728,0.542,-0.462,-0.447,-0.458,-0.438,-0.427,1.694,-0.014,-1.620,0.213,-0.650],[0.696,1.012,0.690,0.647,-0.188,-0.573,1.775,-0.579,-0.021,-0.462,-0.447,-0.458,-0.438,-0.427,0.607,-0.475,-1.077,0.676,-0.650],[1.496,1.012,0.690,-1.017,-0.768,1.746,-0.563,-0.579,-0.988,-0.462,-0.447,-0.458,-0.438,-0.427,1.718,-0.336,-0.172,0.765,-0.650],[1.563,-0.988,0.690,0.503,-0.813,1.746,-0.563,-0.579,0.833,-0.462,-0.447,-0.458,-0.438,-0.427,-0.622,-0.111,-0.172,1.493,-0.650],[0.829,-0.988,1.398,-0.120,-0.623,-0.573,-0.563,-0.579,1.220,-0.462,-0.447,2.184,-0.438,-0.427,0.969,0.563,0.371,1.081,-0.650],[0.696,-0.988,-0.726,-1.752,-0.107,-0.573,1.775,-0.579,-0.594,-0.462,-0.447,-0.458,-0.438,-0.427,0.278,0.202,-1.077,1.645,1.538],[-1.504,1.012,-0.726,-1.140,-0.519,-0.573,-0.563,-0.579,-1.214,-0.462,-0.447,-0.458,2.284,-0.427,0.563,-0.377,-1.439,0.429,-0.650],[0.563,-0.988,-1.433,-1.324,-0.435,1.746,-0.563,-0.579,1.285,2.165,-0.447,-0.458,-0.438,-0.427,1.204,2.226,-0.534,1.170,-0.650],[-1.438,1.012,-1.433,0.764,-0.026,1.746,1.775,-0.579,-0.518,-0.462,-0.447,-0.458,2.284,-0.427,0.554,-0.600,1.095,1.493,1.538],[1.363,-0.988,-0.018,0.517,-0.589,-0.573,-0.563,-0.579,-0.881,2.165,-0.447,-0.458,2.284,2.342,0.693,-0.624,1.276,1.322,-0.650],[-1.638,1.012,-0.018,0.018,0.528,-0.573,-0.563,1.728,-0.512,-0.462,2.236,-0.458,-0.438,-0.427,-1.558,-0.463,1.276,-0.655,-0.650],[-0.904,1.012,1.398,0.035,-0.939,1.746,-0.563,1.728,-0.273,-0.462,-0.447,2.184,-0.438,2.342,-0.681,-0.398,0.009,-0.674,-0.650],[-0.237,1.012,-0.018,1.745,0.158,-0.573,1.775,-0.579,1.007,-0.462,-0.447,2.184,-0.438,2.342,-0.433,-0.451,-1.258,0.150,-0.650],[-1.638,-0.988,1.398,0.273,-0.896,-0.573,-0.563,-0.579,0.988,-0.462,-0.447,2.184,-0.438,-0.427,0.211,0.096,1.095,1.310,-0.650],[-0.304,-0.988,1.398,-1.403,-0.478,-0.573,-0.563,-0.579,0.210,2.165,-0.447,-0.458,-0.438,2.342,0.499,0.653,1.095,-0.363,-0.650],[-1.371,1.012,-0.018,0.333,-0.487,-0.573,-0.563,1.728,-1.239,-0.462,-0.447,-0.458,-0.438,2.342,1.223,-0.652,0.009,0.308,1.538],[0.563,1.012,-1.433,1.183,-0.174,-0.573,-0.563,1.728,-0.232,2.165,2.236,-0.458,2.284,-0.427,-0.396,-0.611,-1.077,0.790,-0.650],[-0.904,-0.988,-0.726,0.061,-0.708,-0.573,-0.563,-0.579,2.008,-0.462,2.236,2.184,-0.438,2.342,0.979,1.364,0.371,-0.427,-0.650],[0.696,1.012,0.690,-1.870,-0.182,-0.573,-0.563,-0.579,0.343,-0.462,-0.447,-0.458,-0.438,-0.427,1.286,1.343,1.638,1.278,1.538],[0.096,1.012,1.398,-0.126,-0.890,-0.573,-0.563,1.728,0.551,-0.462,-0.447,-0.458,-0.438,-0.427,0.674,0.035,0.552,1.107,-0.650]];
const KNN_Y=[1,0,0,1,1,0,0,0,0,0,0,0,0,1,1,1,0,1,0,0,0,1,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0];
function predictKNN(X){
  const Xs=scale(X);
  const ds=KNN_X.map((r,i)=>({d:r.reduce((s,v,j)=>s+(v-Xs[j])**2,0),y:KNN_Y[i]}));
  ds.sort((a,b)=>a.d-b.d);
  return ds.slice(0,KNN_K).reduce((s,p)=>s+p.y,0)/KNN_K;
}

// ─── ALGO REGISTRY ────────────────────────────────────────────────────────
const ALGOS = [
  { id:"lr",  name:"Logistic Regression", short:"LR",  acc:85.2, icon:"📈", color:"#6366f1", desc:"Linear · Interpretatif" },
  { id:"dt",  name:"Decision Tree",       short:"DT",  acc:82.2, icon:"🌳", color:"#10b981", desc:"Berbasis aturan" },
  { id:"rf",  name:"Random Forest",       short:"RF",  acc:85.3, icon:"🌲", color:"#14b8a6", desc:"Ensemble trees" },
  { id:"gb",  name:"Gradient Boosting",   short:"GB",  acc:85.5, icon:"🚀", color:"#f59e0b", desc:"Boosting · Terbaik" },
  { id:"nb",  name:"Naive Bayes",         short:"NB",  acc:84.5, icon:"🔢", color:"#8b5cf6", desc:"Probabilistik" },
  { id:"knn", name:"K-NN (k=9)",          short:"KNN", acc:78.7, icon:"🔍", color:"#ec4899", desc:"Berbasis jarak" },
];
const runPredict = (X,id) => ({lr:predictLR,dt:predictDT,rf:predictRF,gb:predictGB,nb:predictNB,knn:predictKNN}[id]?.(X) ?? 0);

const DEFAULTS = { age:"28",gender:"female",education:"Bachelor",income:"60000",empExp:"3",homeOwnership:"RENT",loanAmount:"10000",loanIntent:"PERSONAL",intRate:"12",credHistLen:"4",creditScore:"650",prevDefaults:"No" };

// ─── RING ─────────────────────────────────────────────────────────────────
function RiskRing({ prob, animating }) {
  const sz=160, sw=12, r=(sz-sw)/2, c=2*Math.PI*r;
  const p = animating ? 0 : prob;
  const clr = p<0.33?"#10b981":p<0.66?"#f59e0b":"#ef4444";
  return (
    <div style={{position:"relative",width:sz,height:sz}}>
      <svg width={sz} height={sz} style={{transform:"rotate(-90deg)"}}>
        <circle cx={sz/2} cy={sz/2} r={r} fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth={sw}/>
        <circle cx={sz/2} cy={sz/2} r={r} fill="none" stroke={clr} strokeWidth={sw}
          strokeDasharray={c} strokeDashoffset={c-p*c} strokeLinecap="round"
          style={{transition:"stroke-dashoffset 0.9s cubic-bezier(0.34,1.56,0.64,1),stroke 0.4s",filter:`drop-shadow(0 0 12px ${clr}88)`}}/>
      </svg>
      <div style={{position:"absolute",inset:0,display:"flex",flexDirection:"column",alignItems:"center",justifyContent:"center",gap:2}}>
        <span style={{fontSize:27,fontWeight:700,color:clr,lineHeight:1}}>{Math.round(p*100)}%</span>
        <span style={{fontSize:9,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.1em"}}>RISIKO GAGAL BAYAR</span>
      </div>
    </div>
  );
}

// ─── INPUT/SELECT ─────────────────────────────────────────────────────────
function FInput({label,prefix,suffix,...props}){
  const [focus,setFocus]=useState(false);
  return(
    <div style={{display:"flex",flexDirection:"column",gap:4}}>
      <label style={{fontSize:10,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.07em",textTransform:"uppercase"}}>{label}</label>
      <div style={{position:"relative"}}>
        {prefix&&<span style={{position:"absolute",left:11,top:"50%",transform:"translateY(-50%)",fontSize:13,color:"rgba(255,255,255,0.3)",pointerEvents:"none"}}>{prefix}</span>}
        {suffix&&<span style={{position:"absolute",right:11,top:"50%",transform:"translateY(-50%)",fontSize:11,color:"rgba(255,255,255,0.22)",pointerEvents:"none"}}>{suffix}</span>}
        <input {...props} onFocus={()=>setFocus(true)} onBlur={()=>setFocus(false)} style={{
          width:"100%",boxSizing:"border-box",
          padding:`10px ${suffix?"50px":"12px"} 10px ${prefix?"25px":"12px"}`,
          borderRadius:9,background:focus?"rgba(99,102,241,0.08)":"rgba(255,255,255,0.04)",
          border:`1.5px solid ${focus?"rgba(99,102,241,0.5)":"rgba(255,255,255,0.08)"}`,
          color:"#f1f5f9",fontSize:13,fontFamily:"Poppins,sans-serif",outline:"none",transition:"all 0.2s"
        }}/>
      </div>
    </div>
  );
}
function FSelect({label,options,...props}){
  const [focus,setFocus]=useState(false);
  return(
    <div style={{display:"flex",flexDirection:"column",gap:4}}>
      <label style={{fontSize:10,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.07em",textTransform:"uppercase"}}>{label}</label>
      <div style={{position:"relative"}}>
        <select {...props} onFocus={()=>setFocus(true)} onBlur={()=>setFocus(false)} style={{
          width:"100%",boxSizing:"border-box",padding:"10px 32px 10px 12px",borderRadius:9,
          background:focus?"rgba(99,102,241,0.08)":"rgba(255,255,255,0.04)",
          border:`1.5px solid ${focus?"rgba(99,102,241,0.5)":"rgba(255,255,255,0.08)"}`,
          color:"#f1f5f9",fontSize:13,fontFamily:"Poppins,sans-serif",outline:"none",appearance:"none",cursor:"pointer",transition:"all 0.2s"
        }}>
          {options.map(o=><option key={o.value??o} value={o.value??o} style={{background:"#161b2e"}}>{o.label??o}</option>)}
        </select>
        <svg style={{position:"absolute",right:10,top:"50%",transform:"translateY(-50%)",pointerEvents:"none"}} width={12} height={12} viewBox="0 0 24 24" fill="none" stroke="rgba(255,255,255,0.3)" strokeWidth="2.5" strokeLinecap="round"><polyline points="6 9 12 15 18 9"/></svg>
      </div>
    </div>
  );
}

// ─── RESPONSIVE HOOK ──────────────────────────────────────────────────────
function useBreakpoint() {
  const [w, setW] = useState(typeof window !== "undefined" ? window.innerWidth : 1024);
  useEffect(() => {
    const fn = () => setW(window.innerWidth);
    window.addEventListener("resize", fn);
    return () => window.removeEventListener("resize", fn);
  }, []);
  return { isMobile: w < 600, isTablet: w < 900, w };
}

// ─── APP ──────────────────────────────────────────────────────────────────
export default function App() {
  const [form, setForm] = useState(DEFAULTS);
  const [algo, setAlgo] = useState("lr");
  const [results, setResults] = useState(null);
  const [animating, setAnimating] = useState(false);
  const [tab, setTab] = useState("applicant");
  const [compareMode, setCompareMode] = useState(false);
  const [ready, setReady] = useState(false);
  const { isMobile, isTablet } = useBreakpoint();

  useEffect(()=>{
    const l=document.createElement("link"); l.rel="stylesheet"; l.href=POPPINS;
    document.head.appendChild(l); setTimeout(()=>setReady(true),80);
  },[]);

  const set = k => e => setForm(p=>({...p,[k]:e.target.value}));

  const handlePredict = () => {
    setAnimating(true);
    setTimeout(()=>{
      const X = buildFeatures(form);
      if(compareMode){ const r={}; ALGOS.forEach(a=>{r[a.id]=runPredict(X,a.id);}); setResults(r); }
      else setResults({[algo]:runPredict(X,algo)});
      setAnimating(false);
    },700);
  };

  const curProb = results?.[algo] ?? null;
  const lpi = (parseFloat(form.loanAmount)/parseFloat(form.income))||0;
  const curAlgo = ALGOS.find(a=>a.id===algo);
  const verdict = curProb!=null ? curProb<0.33
    ?{label:"Risiko Rendah",desc:"Pinjaman kemungkinan besar dilunasi tepat waktu",color:"#10b981",bg:"rgba(16,185,129,0.07)",border:"rgba(16,185,129,0.2)"}
    :curProb<0.66
    ?{label:"Risiko Sedang",desc:"Tinjau dengan teliti sebelum menyetujui",color:"#f59e0b",bg:"rgba(245,158,11,0.07)",border:"rgba(245,158,11,0.2)"}
    :{label:"Risiko Tinggi",desc:"Probabilitas gagal bayar sangat tinggi",color:"#ef4444",bg:"rgba(239,68,68,0.07)",border:"rgba(239,68,68,0.2)"}
    :null;

  const TABS=[{id:"applicant",label:"Pemohon"},{id:"loan",label:"Pinjaman"},{id:"credit",label:"Kredit"}];

  return (
    <div style={{minHeight:"100vh",background:"#0a0d14",fontFamily:"Poppins,sans-serif",color:"#e2e8f0",padding:isMobile?"16px 12px 48px":isTablet?"24px 20px 48px":"30px 32px 56px",opacity:ready?1:0,transition:"opacity 0.5s",boxSizing:"border-box"}}>
      <div style={{width:"100%",maxWidth:1400,margin:"0 auto"}}>

        {/* HEADER */}
        <div style={{marginBottom:24,display:"flex",alignItems:"center",justifyContent:"space-between",flexWrap:"wrap",gap:10}}>
          <div style={{display:"flex",alignItems:"center",gap:13}}>
            <div style={{width:42,height:42,borderRadius:12,background:"linear-gradient(135deg,#6366f1,#8b5cf6)",display:"flex",alignItems:"center",justifyContent:"center",fontSize:19,boxShadow:"0 6px 18px rgba(99,102,241,0.35)",flexShrink:0}}>💳</div>
            <div>
              <h1 style={{margin:0,fontSize:20,fontWeight:700,color:"#f8fafc",letterSpacing:"-0.03em"}}>Credit Risk Predictor</h1>
              <p style={{margin:0,fontSize:11,color:"rgba(255,255,255,0.22)"}}>6 Algoritma ML · 19 Fitur · scikit-learn</p>
            </div>
          </div>
          <button onClick={()=>{setCompareMode(m=>!m);setResults(null);}} style={{
            padding:"7px 14px",borderRadius:9,border:`1.5px solid ${compareMode?"rgba(99,102,241,0.5)":"rgba(255,255,255,0.1)"}`,
            background:compareMode?"rgba(99,102,241,0.15)":"rgba(255,255,255,0.03)",
            color:compareMode?"#a5b4fc":"rgba(255,255,255,0.4)",
            fontSize:12,fontWeight:600,fontFamily:"Poppins,sans-serif",cursor:"pointer",transition:"all 0.2s",
            display:"flex",alignItems:"center",gap:5
          }}>
            <span>⚖️</span>{compareMode?"Mode Perbandingan ON":"Mode Perbandingan OFF"}
          </button>
        </div>

        {/* ALGO CARDS */}
        <div style={{display:"grid",gridTemplateColumns:isMobile?"repeat(3,1fr)":"repeat(6,1fr)",gap:7,marginBottom:18}}>
          {ALGOS.map(a=>{
            const active=algo===a.id;
            const prob=results?.[a.id];
            const rc=prob==null?null:prob<0.33?"#10b981":prob<0.66?"#f59e0b":"#ef4444";
            return(
              <button key={a.id} onClick={()=>setAlgo(a.id)} style={{
                padding:"9px 4px",borderRadius:11,cursor:"pointer",textAlign:"center",
                border:`1.5px solid ${active?a.color+"55":"rgba(255,255,255,0.07)"}`,
                background:active?`${a.color}15`:"rgba(255,255,255,0.025)",transition:"all 0.2s",
                display:"flex",flexDirection:"column",alignItems:"center",gap:3
              }}>
                <span style={{fontSize:17}}>{a.icon}</span>
                <span style={{fontSize:8.5,fontWeight:600,color:active?a.color:"rgba(255,255,255,0.35)",lineHeight:1.3,textAlign:"center"}}>
                  {a.name.split(" ").map((w,i)=><span key={i} style={{display:"block"}}>{w}</span>)}
                </span>
                {compareMode&&prob!=null
                  ?<span style={{fontSize:11,fontWeight:700,color:rc,marginTop:1}}>{Math.round(prob*100)}%</span>
                  :<span style={{fontSize:9,color:"rgba(255,255,255,0.2)",marginTop:1}}>{a.acc}%</span>}
              </button>
            );
          })}
        </div>

        {/* ALGO INFO STRIP */}
        {!compareMode&&curAlgo&&(
          <div style={{marginBottom:14,padding:"9px 14px",borderRadius:10,background:`${curAlgo.color}10`,border:`1px solid ${curAlgo.color}30`,display:"flex",alignItems:"center",gap:8,flexWrap:"wrap"}}>
            <span style={{fontSize:18}}>{curAlgo.icon}</span>
            <span style={{fontSize:12,fontWeight:600,color:curAlgo.color}}>{curAlgo.name}</span>
            {!isMobile&&<span style={{fontSize:11,color:"rgba(255,255,255,0.28)"}}>{curAlgo.desc}</span>}
            <span style={{marginLeft:"auto",fontSize:11,color:"rgba(255,255,255,0.22)"}}>Akurasi: {curAlgo.acc}%</span>
          </div>
        )}

        {/* MAIN 2-COL */}
        <div style={{display:"grid",gridTemplateColumns:isTablet?"1fr":"1fr 300px",gap:20,alignItems:"start"}}>

          {/* LEFT */}
          <div style={{display:"flex",flexDirection:"column",gap:12}}>
            {/* Tabs */}
            <div style={{display:"grid",gridTemplateColumns:"repeat(3,1fr)",gap:3,padding:3,borderRadius:13,background:"rgba(255,255,255,0.03)",border:"1.5px solid rgba(255,255,255,0.06)"}}>
              {TABS.map(t=>(
                <button key={t.id} onClick={()=>setTab(t.id)} style={{
                  padding:"8px",border:"none",borderRadius:9,cursor:"pointer",
                  fontFamily:"Poppins,sans-serif",fontSize:12,fontWeight:500,
                  background:tab===t.id?"rgba(99,102,241,0.2)":"transparent",
                  color:tab===t.id?"#a5b4fc":"rgba(255,255,255,0.3)",transition:"all 0.2s"
                }}>{t.label}</button>
              ))}
            </div>

            {/* Fields */}
            <div style={{background:"rgba(255,255,255,0.025)",border:"1.5px solid rgba(255,255,255,0.07)",borderRadius:15,padding:20}}>
              {tab==="applicant"&&(
                <div style={{display:"grid",gridTemplateColumns:isMobile?"1fr":"1fr 1fr",gap:13}}>
                  <FInput label="Usia" type="number" min="18" max="100" value={form.age} onChange={set("age")}/>
                  <FSelect label="Jenis Kelamin" value={form.gender} onChange={set("gender")} options={[{value:"female",label:"Perempuan"},{value:"male",label:"Laki-laki"}]}/>
                  <FSelect label="Pendidikan" value={form.education} onChange={set("education")} options={["High School","Associate","Bachelor","Master","Doctorate"].map(e=>({value:e,label:e}))}/>
                  <FInput label="Pendapatan Tahunan" prefix="$" type="number" value={form.income} onChange={set("income")}/>
                  <FInput label="Pengalaman Kerja (thn)" type="number" min="0" value={form.empExp} onChange={set("empExp")}/>
                  <FSelect label="Kepemilikan Rumah" value={form.homeOwnership} onChange={set("homeOwnership")} options={[{value:"RENT",label:"Sewa"},{value:"OWN",label:"Milik Sendiri"},{value:"MORTGAGE",label:"KPR"},{value:"OTHER",label:"Lainnya"}]}/>
                </div>
              )}
              {tab==="loan"&&(
                <div style={{display:"grid",gridTemplateColumns:isMobile?"1fr":"1fr 1fr",gap:13}}>
                  <FInput label="Jumlah Pinjaman" prefix="$" type="number" value={form.loanAmount} onChange={set("loanAmount")}/>
                  <FSelect label="Tujuan Pinjaman" value={form.loanIntent} onChange={set("loanIntent")} options={[{value:"PERSONAL",label:"Personal"},{value:"EDUCATION",label:"Pendidikan"},{value:"MEDICAL",label:"Kesehatan"},{value:"HOMEIMPROVEMENT",label:"Renovasi Rumah"},{value:"DEBTCONSOLIDATION",label:"Konsolidasi Utang"},{value:"VENTURE",label:"Bisnis/Usaha"}]}/>
                  <FInput label="Suku Bunga" suffix="% / thn" type="number" step="0.1" value={form.intRate} onChange={set("intRate")}/>
                  <div style={{padding:13,borderRadius:9,background:"rgba(99,102,241,0.07)",border:"1.5px solid rgba(99,102,241,0.15)"}}>
                    <div style={{fontSize:9,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.06em",marginBottom:4}}>PINJAMAN / PENDAPATAN</div>
                    <div style={{fontSize:19,fontWeight:700,color:lpi>0.35?"#f87171":"#a5b4fc",lineHeight:1}}>{(lpi*100).toFixed(1)}%</div>
                    <div style={{fontSize:10,color:"rgba(255,255,255,0.22)",marginTop:3}}>${Number(form.loanAmount||0).toLocaleString()} dari ${Number(form.income||0).toLocaleString()}</div>
                  </div>
                </div>
              )}
              {tab==="credit"&&(
                <div style={{display:"grid",gridTemplateColumns:isMobile?"1fr":"1fr 1fr",gap:13}}>
                  <FInput label="Skor Kredit" type="number" min="300" max="850" value={form.creditScore} onChange={set("creditScore")}/>
                  <FInput label="Riwayat Kredit (thn)" type="number" min="0" value={form.credHistLen} onChange={set("credHistLen")}/>
                  <FSelect label="Pernah Gagal Bayar" value={form.prevDefaults} onChange={set("prevDefaults")} options={[{value:"No",label:"Tidak"},{value:"Yes",label:"Ya"}]}/>
                  <div style={{padding:13,borderRadius:9,background:"rgba(255,255,255,0.025)",border:"1.5px solid rgba(255,255,255,0.07)"}}>
                    <div style={{fontSize:9,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.06em",marginBottom:4}}>KATEGORI KREDIT</div>
                    {(()=>{const s=parseFloat(form.creditScore);const [lb,cl]=s>=750?["Sangat Baik","#10b981"]:s>=700?["Baik","#34d399"]:s>=670?["Cukup","#f59e0b"]:s>=580?["Buruk","#f87171"]:["Sangat Buruk","#ef4444"];return<><div style={{fontSize:16,fontWeight:700,color:cl,lineHeight:1}}>{lb}</div><div style={{fontSize:10,color:"rgba(255,255,255,0.22)",marginTop:3}}>Skor: {form.creditScore}</div></>;})()}
                  </div>
                </div>
              )}
            </div>

            {/* Button */}
            <button onClick={handlePredict} disabled={animating} style={{
              padding:13,border:"none",borderRadius:11,
              background:animating?"rgba(99,102,241,0.25)":`linear-gradient(135deg,${curAlgo?.color||"#6366f1"},#8b5cf6)`,
              color:"#fff",fontSize:13,fontWeight:600,fontFamily:"Poppins,sans-serif",
              cursor:animating?"not-allowed":"pointer",
              boxShadow:animating?"none":`0 8px 22px ${curAlgo?.color||"#6366f1"}55`,
              transition:"all 0.25s"
            }}>
              {animating?"Menganalisis…":compareMode?`⚖️ Bandingkan Semua (6 Algoritma)`:`${curAlgo?.icon} Prediksi dengan ${curAlgo?.name}`}
            </button>

            {/* Compare chart */}
            {compareMode&&results&&(
              <div style={{background:"rgba(255,255,255,0.025)",border:"1.5px solid rgba(255,255,255,0.07)",borderRadius:14,padding:16}}>
                <div style={{fontSize:10,fontWeight:600,color:"rgba(255,255,255,0.28)",letterSpacing:"0.06em",marginBottom:12}}>PERBANDINGAN SEMUA ALGORITMA</div>
                {ALGOS.map(a=>{
                  const p=results[a.id]??0;
                  const rc=p<0.33?"#10b981":p<0.66?"#f59e0b":"#ef4444";
                  const sel=algo===a.id;
                  return(
                    <div key={a.id} onClick={()=>setAlgo(a.id)} style={{marginBottom:9,cursor:"pointer"}}>
                      <div style={{display:"flex",justifyContent:"space-between",marginBottom:3}}>
                        <span style={{fontSize:11,fontWeight:sel?600:400,color:sel?a.color:"rgba(255,255,255,0.45)",display:"flex",alignItems:"center",gap:4}}>
                          <span>{a.icon}</span>{a.name}
                          {sel&&<span style={{fontSize:9,background:`${a.color}22`,color:a.color,borderRadius:4,padding:"1px 5px",marginLeft:3}}>aktif</span>}
                        </span>
                        <span style={{fontSize:11,fontWeight:700,color:rc}}>{Math.round(p*100)}%</span>
                      </div>
                      <div style={{height:5,borderRadius:3,background:"rgba(255,255,255,0.06)",overflow:"hidden"}}>
                        <div style={{height:"100%",width:`${p*100}%`,borderRadius:3,background:`linear-gradient(90deg,${a.color},${rc})`,transition:"width 0.8s cubic-bezier(0.34,1.56,0.64,1)",boxShadow:`0 0 6px ${rc}55`}}/>
                      </div>
                    </div>
                  );
                })}
                {/* Consensus */}
                <div style={{marginTop:12,paddingTop:10,borderTop:"1px solid rgba(255,255,255,0.06)"}}>
                  <div style={{fontSize:10,fontWeight:600,color:"rgba(255,255,255,0.25)",letterSpacing:"0.06em",marginBottom:5}}>KONSENSUS (RATA-RATA)</div>
                  {(()=>{const avg=Object.values(results).reduce((s,v)=>s+v,0)/ALGOS.length;const ac=avg<0.33?"#10b981":avg<0.66?"#f59e0b":"#ef4444";return<div style={{fontSize:15,fontWeight:700,color:ac}}>{Math.round(avg*100)}% — {avg<0.33?"Risiko Rendah":avg<0.66?"Risiko Sedang":"Risiko Tinggi"}</div>;})()}
                </div>
              </div>
            )}
          </div>

          {/* RIGHT */}
          <div style={{display:"flex",flexDirection:"column",gap:13}}>
            {/* Ring */}
            <div style={{background:"rgba(255,255,255,0.025)",border:"1.5px solid rgba(255,255,255,0.07)",borderRadius:15,padding:"22px 16px 18px",display:"flex",flexDirection:isTablet&&!isMobile?"row":"column",alignItems:"center",gap:14,justifyContent:"center"}}>
              <RiskRing prob={curProb??0} animating={animating}/>
              {verdict?(
                <div style={{width:"100%",textAlign:"center",borderRadius:9,padding:"11px 12px",background:verdict.bg,border:`1.5px solid ${verdict.border}`}}>
                  <div style={{fontSize:13,fontWeight:700,color:verdict.color}}>{verdict.label}</div>
                  <div style={{fontSize:10,color:"rgba(255,255,255,0.28)",marginTop:3,lineHeight:1.5}}>{verdict.desc}</div>
                </div>
              ):(
                <div style={{fontSize:11,color:"rgba(255,255,255,0.18)",textAlign:"center",lineHeight:1.7}}>Isi data pemohon<br/>lalu jalankan prediksi</div>
              )}
            </div>

            {/* Stats */}
            <div style={{display:"grid",gridTemplateColumns:isTablet&&!isMobile?"repeat(4,1fr)":"1fr 1fr",gap:7}}>
              {[["Pendapatan",`$${Number(form.income||0).toLocaleString()}`,"USD",false],
                ["Pinjaman",`$${Number(form.loanAmount||0).toLocaleString()}`,"USD",false],
                ["Suku Bunga",`${form.intRate}%`,parseFloat(form.intRate)>15?"Tinggi":"Normal",parseFloat(form.intRate)>15],
                ["Pinj/Pendapatan",`${(lpi*100).toFixed(1)}%`,lpi>0.35?"Rasio tinggi":"Rasio aman",lpi>0.35]
              ].map(([lb,v,sub,warn])=>(
                <div key={lb} style={{padding:11,borderRadius:11,background:warn?"rgba(239,68,68,0.06)":"rgba(255,255,255,0.03)",border:`1.5px solid ${warn?"rgba(239,68,68,0.2)":"rgba(255,255,255,0.07)"}`}}>
                  <div style={{fontSize:9,fontWeight:600,color:"rgba(255,255,255,0.25)",letterSpacing:"0.06em",marginBottom:3}}>{lb}</div>
                  <div style={{fontSize:14,fontWeight:700,color:warn?"#f87171":"#e2e8f0",lineHeight:1}}>{v}</div>
                  {sub&&<div style={{fontSize:9,color:"rgba(255,255,255,0.2)",marginTop:3}}>{sub}</div>}
                </div>
              ))}
            </div>

            {/* Model info */}
            <div style={{background:"rgba(255,255,255,0.015)",border:"1.5px solid rgba(255,255,255,0.05)",borderRadius:11,padding:13}}>
              <p style={{margin:"0 0 9px",fontSize:9,fontWeight:600,color:"rgba(255,255,255,0.2)",letterSpacing:"0.08em"}}>INFO MODEL AKTIF</p>
              <div style={{display:"grid",gridTemplateColumns:isTablet&&!isMobile?"repeat(5,1fr)":"1fr",gap:isTablet&&!isMobile?8:0}}>
              {[["Algoritma",curAlgo?.name],["Akurasi",`${curAlgo?.acc}%`],["Fitur","19"],["Threshold","p ≥ 0.50"],["Library","scikit-learn"]].map(([k,v],i,arr)=>(
                <div key={k} style={{display:"flex",flexDirection:isTablet&&!isMobile?"column":"row",justifyContent:"space-between",alignItems:isTablet&&!isMobile?"flex-start":"center",padding:"4px 0",borderBottom:isTablet&&!isMobile?"none":i<arr.length-1?"1px solid rgba(255,255,255,0.04)":"none",gap:2}}>
                  <span style={{fontSize:10,color:"rgba(255,255,255,0.22)"}}>{k}</span>
                  <span style={{fontSize:10,fontWeight:600,color:k==="Algoritma"?curAlgo?.color:"rgba(255,255,255,0.42)"}}>{v}</span>
                </div>
              ))}
              </div>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
