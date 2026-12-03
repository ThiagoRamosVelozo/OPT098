# -*- coding: utf-8 -*-
# %% [0] Configuração ------------------------------------------------------------
"""
Pipeline BETA (SSVEP-BCI) em 4 etapas: 1 Carregamento | 2 Pré-processamento | 3 Visualizações | 4 Extração de características.
As etapas 1 e 2 rodam para TODOS os sujeitos antes de seguir; as figuras (etapa 3) mostram um sujeito sorteado.
Memória: cada sujeito ocupa ~60 MB depois do pré-processamento (float32): ~4 GB para S1-S70. Reduza SUBJECTS se faltar RAM.
O dataset já vem com notch 50 Hz, passa-banda 3-100 Hz, 250 Hz e referência Cz (gravado fora de sala blindada).
Por isso NÃO há notch extra (nem de 60 Hz: o dado é da China, rede de 50 Hz).
"""
import gc, json, os, re, shutil, subprocess, sys, time, traceback, urllib.request, warnings
from pathlib import Path
from types import SimpleNamespace
try:
    import mne
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mne"]); import mne
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from mne.time_frequency import psd_array_welch
from scipy import io as sio
from scipy.signal import butter, sosfiltfilt
mne.set_log_level("WARNING")

def log(msg):                                           # mensagens de andamento
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

# ---- O que processar ----
SUBJECTS = list(range(1, 71))      # S1..S70
VIZ_SUBJECT = None                 # sujeito mostrado nas figuras: None = sorteia entre os processados (ou ponha um número)
SAMPLE_TRIAL = 0                   # trial mostrado (se não for hit, usa o primeiro hit do sujeito)
SHOW_FIGS = True
DATA_DIR = Path(os.environ.get("BETA_DIR", "beta_data"))   # .mat do BETA
OUT_DIR = Path(os.environ.get("BETA_OUT", "beta_out"))     # CSVs e figuras
(OUT_DIR / "figs").mkdir(parents=True, exist_ok=True)

# ---- Dataset ----
FS, PRE_S = 250, 0.5               # Hz; segundos de epoch antes do estímulo
LATENCY_SAMPLES = 32               # latência visual ~130 ms (artigo, seção 4.3) = 32 amostras (128 ms)

# ---- Tratamento de ruído ----
BP_LOW, BP_HIGH, BP_ORDER = 6.0, 30.0, 4   # passa-banda de fase zero; teto de 30 Hz como no dataset P300 da aula
                                           # (o artigo usa 6-80 Hz: harmônicos acima de 30 Hz saem; compare se quiser)
REF_MODE = "car_clean"             # "none" (Cz) | "car64" (média dos 64 canais) | "car_clean" (média só dos canais limpos)
REF_EXCLUDE = ["FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F8",     # olhos (piscada)
               "FT7", "FT8", "T7", "T8", "TP7", "TP8",            # músculo temporal
               "M1", "M2", "CB1", "CB2"]                          # mastoides / pescoço
BAD_CH_Z, BAD_OCC_RATIO = 4.0, 3.0          # canal ruim: z robusto do DP > 4; occipital: DP > 3x (ou < 1/3) da mediana do grupo
ARTIFACT_Z, ARTIFACT_ABS_UV = 3.5, 100.0    # trial com artefato (só marcado, não descartado)

# ---- Classificação (define hit/miss) ----
CCA_NH = 5                         # harmônicos nas referências (só entram os abaixo de BP_HIGH)
CCA_WINDOWS = [0.6, 1.0, 1.4, 2.0, 2.5, 3.0]   # janelas em s (as maiores que o estímulo do sujeito são puladas: S1-S15 têm 2 s)
HIT_WINDOW = 1.0                   # janela que define hit/miss
GAZE_SHIFT_S = 0.55                # tempo de troca de olhar no ITR (artigo)
SNR_DF = 0.2                       # resolução do SNR do artigo (zero-padding até 5 s)

# ---- Extração ----
FEATURE_BAND = (8.0, 30.0)         # faixa de frequências das features
FEATURE_WINDOW_S = 2.0             # janela FIXA para todos (S1-S15 têm 2 s, S16-S70 têm 3 s): features comparáveis entre sujeitos
FEATURE_SIGNAL = "filtrado"        # "filtrado" (ref. + passa-banda 6-30) | "nativo" (dado como veio: não depende do filtro)
MASK_BAD_CHANNELS = True           # features dos canais ruins viram NaN (a tabela mantém as 64 linhas por trial)

# ---- Figura do evento (estilo do notebook do professor) ----
EVENT_CHANNELS = ["FZ", "CZ", "P3", "PZ", "P4", "PO7", "PO8", "OZ"]
EVENT_SAMPLES = 32                 # 32 amostras = 0,124 s (aumente para ver mais ciclos)

FALLBACK_CH = ["FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2","F4","F6","F8","FT7","FC5","FC3","FC1","FCZ",
               "FC2","FC4","FC6","FT8","T7","C5","C3","C1","CZ","C2","C4","C6","T8","M1","TP7","CP5","CP3","CP1","CPZ",
               "CP2","CP4","CP6","TP8","M2","P7","P5","P3","P1","PZ","P2","P4","P6","P8","PO7","PO5","PO3","POZ","PO4",
               "PO6","PO8","CB1","O1","OZ","O2","CB2"]
OCC9 = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]   # canais do experimento online do artigo
FALLBACK_FREQS = np.concatenate((np.round(np.arange(8.6, 15.8 + 1e-9, .2), 1), np.round(np.arange(8.0, 8.4 + 1e-9, .2), 1)))


# %% [1] ETAPA 1 - CARREGAMENTO --------------------------------------------------
FIGSHARE_API = "https://api.figshare.com/v2/articles/12264401"
KNOWN = {f"S{n}.mat": f"https://ndownloader.figshare.com/files/{i}" for n, i in zip(range(1, 16), [
    22620932, 22620938, 22620944, 22620947, 22620950, 22620956, 22621247, 22618196,
    22620971, 22620983, 22620986, 22620989, 22620992, 22620995, 22620998])}      # links diretos de S1-S15

def ensure_data(subjects):
    """Baixa só os S{n}.mat que faltam em DATA_DIR. Retorna {n: caminho}."""
    have = lambda: {int(m[1]): p for p in DATA_DIR.rglob("*.mat") if (m := re.fullmatch(r"s(\d+)\.mat", p.name.lower()))} \
        if DATA_DIR.exists() else {}
    idx = have(); missing = [n for n in subjects if n not in idx]
    if missing:
        log(f"Baixando {len(missing)} arquivo(s) para ‘{DATA_DIR}’...")
        api = {}
        try:                                                    # lista de arquivos do Figshare (paginada)
            for page in range(1, 11):
                js = json.load(urllib.request.urlopen(f"{FIGSHARE_API}/files?page={page}&page_size=100", timeout=15))
                if not js or set(f["name"] for f in js) <= set(api): break
                api.update({f["name"]: f["download_url"] for f in js})
        except Exception as e:
            log(f"  API do Figshare indisponível ({e}); usando links conhecidos")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for n in missing:
            name = f"S{n}.mat"
            for url in [u for u in (api.get(name), KNOWN.get(name)) if u]:
                try:
                    log(f"  {name} <- {url}")
                    with urllib.request.urlopen(url, timeout=60) as r, open(DATA_DIR / (name + ".part"), "wb") as f:
                        shutil.copyfileobj(r, f)
                    os.replace(DATA_DIR / (name + ".part"), DATA_DIR / name); break
                except Exception as e:
                    log(f"  falhou: {e!r}")
        idx = have()
    lost = [n for n in subjects if n not in idx]
    if lost: log(f"AVISO: sem arquivo para {lost}. Baixe em figshare.com/articles/dataset/The_BETA_database/12264401")
    return idx

def _num(v):
    try: return float(np.ravel(v)[0])
    except Exception: return np.nan

def load_data(n, path):
    """Lê o .mat. Trial = bloco*40 + alvo. Retorna X_raw (trials, 64 canais, T) em µV, como veio."""
    m = sio.loadmat(path, struct_as_record=False, squeeze_me=True)["data"]
    eeg = m.EEG                                                 # (64, T, 4 blocos, 40 alvos)
    info = getattr(m, "suppl_info", None)
    suppl = {k: getattr(info, k) for k in getattr(info, "_fieldnames", [])} if info is not None else {}
    freqs = np.asarray(suppl.get("freqs", FALLBACK_FREQS), float).ravel()
    try: ch = [str(r[3]).strip().upper() for r in np.asarray(suppl["chan"], dtype=object)]
    except Exception: ch = list(FALLBACK_CH)
    n_ch, T, n_blk, n_tgt = eeg.shape
    if np.isfinite(_num(suppl.get("srate"))) and abs(_num(suppl["srate"]) - FS) > 1e-6:
        warnings.warn(f"srate do arquivo = {suppl['srate']} Hz, mas FS = {FS}")
    X = np.transpose(eeg, (2, 3, 0, 1)).reshape(n_blk * n_tgt, n_ch, T).astype(np.float32)   # float32: metade da memória
    meta = pd.DataFrame({"trial": np.arange(n_blk * n_tgt), "bloco": np.repeat(np.arange(n_blk), n_tgt),
                         "alvo": np.tile(np.arange(n_tgt), n_blk)})
    meta["freq"] = freqs[meta["alvo"]]
    stim_s = T / FS - 2 * PRE_S                                 # 2 s (S1-S15) ou 3 s (S16-S70)
    return SimpleNamespace(n=n, suppl=suppl, freqs=freqs, ch=ch, X_raw=X, meta=meta, labels=meta["alvo"].to_numpy(),
                           blocks=meta["bloco"].to_numpy(), stim_s=stim_s, n_stim=int(round(stim_s * FS)),
                           occ=[ch.index(c) for c in OCC9 if c in ch], times=np.arange(T) / FS - PRE_S)

log(f"ETAPA 1 - Carregamento de {len(SUBJECTS)} sujeitos")
index = ensure_data(SUBJECTS)
data = {}                                                       # {n: dados do sujeito}
for k, n in enumerate(SUBJECTS, 1):
    if n not in index:
        log(f"[{k}/{len(SUBJECTS)}] S{n}: sem arquivo (pulado)"); continue
    try:
        data[n] = load_data(n, index[n]); d = data[n]
        log(f"[{k}/{len(SUBJECTS)}] S{n}: {d.X_raw.shape[0]} trials, {d.X_raw.shape[1]} canais, estímulo de {d.stim_s:g} s")
    except Exception as e:
        log(f"[{k}/{len(SUBJECTS)}] S{n}: FALHOU ao carregar ({e!r})")
log(f"Etapa 1 concluída: {len(data)} sujeito(s) carregado(s)")


# %% [2] ETAPA 2 - PRÉ-PROCESSAMENTO (ruído) ------------------------------------
def robust_z(v):                                                # z com mediana/MAD: outliers não distorcem a escala
    med = np.median(v); return (v - med) / (1.4826 * np.median(np.abs(v - med)) + 1e-12)

def preprocess(d, keep_full=False):
    """canais ruins -> referência -> passa-banda -> recorte da janela (estímulo + latência) -> marca trials com artefato.
    Guarda só as janelas (X_stim filtrada, X_nat como veio) para poupar memória; keep_full=True mantém também o epoch inteiro."""
    Xraw = d.X_raw.astype(np.float64)
    # 1) canais ruins: DP típico fora do padrão (occipitais comparados só entre si, pois o alfa os deixa maiores)
    sd = np.median(Xraw.std(axis=-1), axis=0)
    d.bad = (sd < 0.05 * np.median(sd)) | (np.abs(robust_z(np.log(sd + 1e-12))) > BAD_CH_Z)
    ref = np.median(sd[d.occ])
    for c in d.occ: d.bad[c] = sd[c] > BAD_OCC_RATIO * ref or sd[c] < ref / BAD_OCC_RATIO
    d.occ_ok = [c for c in d.occ if not d.bad[c]]
    if len(d.occ_ok) < 3: d.occ_ok = list(d.occ)
    # 2) referência (o dado vem em Cz); "car_clean" não deixa EOG/EMG/pescoço contaminarem a média
    X = Xraw
    if REF_MODE != "none":
        pool = np.arange(len(d.ch)) if REF_MODE == "car64" else \
            [i for i, c in enumerate(d.ch) if c not in REF_EXCLUDE and not d.bad[i]]
        X = X - X[:, pool].mean(axis=1, keepdims=True)
    # 3) passa-banda de fase zero no epoch INTEIRO (sem efeito de borda na janela) e só depois recorta
    d.X_filt = sosfiltfilt(butter(BP_ORDER, [BP_LOW, BP_HIGH], btype="band", fs=FS, output="sos"), X, axis=-1)
    pre = int(round(PRE_S * FS)); s0 = pre + LATENCY_SAMPLES
    d.X_stim = d.X_filt[..., s0:s0 + d.n_stim].astype(np.float32)   # janela de análise (filtrada)
    d.X_nat = Xraw[..., pre:pre + d.n_stim].astype(np.float32)      # como veio (o SNR do artigo é calculado assim)
    # 4) trials com artefato: DP do pior canal occipital muito alto (z robusto) ou pico absoluto alto
    Xo = d.X_stim[:, d.occ_ok].astype(np.float64)
    d.artifact = (robust_z(np.log(Xo.std(-1).max(1) + 1e-12)) > ARTIFACT_Z) | (np.abs(Xo).max((1, 2)) > ARTIFACT_ABS_UV)
    d.ptp = np.ptp(Xo, axis=-1).max(1)
    if not keep_full:
        del d.X_filt, d.X_raw                                   # libera memória
    return d

log(f"ETAPA 2 - Pré-processamento de {len(data)} sujeitos")
for k, n in enumerate(list(data), 1):
    try:
        d = preprocess(data[n])
        log(f"[{k}/{len(data)}] S{n}: canais ruins = {[c for c, b in zip(d.ch, d.bad) if b] or 'nenhum'} | "
            f"trials com artefato = {int(d.artifact.sum())}/{len(d.artifact)}")
    except Exception as e:
        log(f"[{k}/{len(data)}] S{n}: FALHOU no pré-processamento ({e!r}); removido"); del data[n]
    gc.collect()
log(f"Etapa 2 concluída (referência {REF_MODE}, passa-banda {BP_LOW:g}-{BP_HIGH:g} Hz). "
    f"Memória das janelas: ~{sum(x.X_stim.nbytes + x.X_nat.nbytes for x in data.values()) / 1e9:.1f} GB")


# %% [3] ETAPA 3 - VISUALIZAÇÕES -------------------------------------------------
# 3.1 classificação CCA (define hit/miss) e SNR; 3.2 figuras
def cca_refs(f_list, n):
    """Bases ortonormais (alvos, n, 2*CCA_NH) de seno/cosseno; só harmônicos abaixo de BP_HIGH (os outros o filtro removeu)."""
    t = np.arange(n) / FS; B = np.zeros((len(f_list), n, 2 * CCA_NH))
    for k, f in enumerate(f_list):
        hs = [h for h in range(1, CCA_NH + 1) if h * f < BP_HIGH] or [1]
        Y = np.column_stack([fn(2 * np.pi * h * f * t) for h in hs for fn in (np.sin, np.cos)]); Y -= Y.mean(0)
        B[k, :, :Y.shape[1]] = np.linalg.qr(Y)[0]
    return B

def cca_rho(X, B):                                              # maior correlação canônica com cada alvo (SVD em lote)
    Qx = np.linalg.qr(X - X.mean(0))[0]
    return np.linalg.svd(np.einsum("nc,knd->kcd", Qx, B), compute_uv=False)[:, 0]

def itr_bpm(M, P, T):                                           # ITR de Wolpaw (bits/min); 0 se abaixo do acaso
    if P <= 1 / M: return 0.0
    if P >= 1: return 60 * np.log2(M) / T
    return 60 * (np.log2(M) + P * np.log2(P) + (1 - P) * np.log2((1 - P) / (M - 1))) / T

def snr_db(psd, f0, nh=5):                                      # SNR estreita (Eq. 3) e ampla (Eq. 4) do artigo
    i = lambda f: int(round(f / SNR_DF)); amp = np.sqrt(psd); i0 = i(f0)
    nb = [i0 + s * k for k in range(1, 6) for s in (-1, 1)]
    sig = psd[:, [i(h * f0) for h in range(1, nh + 1)]].sum(-1)
    return 20 * np.log10(amp[:, i0] / amp[:, nb].mean(-1)), 10 * np.log10(sig / (psd.sum(-1) - sig))

def classify(d):
    """CCA nos canais occipitais bons (sinal filtrado) por janela + SNR (dado como veio, como no artigo)."""
    Xo, M = d.X_stim[:, d.occ_ok].astype(np.float64), len(d.freqs)
    d.acc, d.itr = {}, {}
    for w in (w for w in CCA_WINDOWS if round(w * FS) <= d.n_stim):
        nw = round(w * FS); B = cca_refs(d.freqs, nw)
        rho = np.stack([cca_rho(Xo[i][:, :nw].T, B) for i in range(len(Xo))])
        hit = rho.argmax(1) == d.labels
        d.acc[w], d.itr[w] = hit.mean(), itr_bpm(M, hit.mean(), w + GAZE_SHIFT_S)
        if w == HIT_WINDOW: d.rho, d.hit = rho, hit
    f0 = d.freqs[d.labels]
    psd, _ = psd_array_welch(d.X_nat.astype(np.float64), sfreq=FS, fmin=0, fmax=FS / 2, n_fft=int(FS / SNR_DF), n_per_seg=d.n_stim,
                             n_overlap=0, window="boxcar", verbose=False)
    d.snr_n, d.snr_w = (np.stack(a) for a in zip(*[snr_db(psd[i], f0[i]) for i in range(len(psd))]))
    d.bci_q = 15 * (np.nanmean(d.snr_w[:, d.occ]) + 13.78) / 2.31 + 100   # BCI quotient (Eq. 7 do artigo)
    return d

def save_fig(fig, name):
    fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(OUT_DIR / "figs" / f"{name}.png", dpi=130, bbox_inches="tight")
    if SHOW_FIGS: plt.show()
    plt.close(fig)

def plot_event(d, trial=0, depois=True):
    """Um evento 'hit', 8 canais isolados: amplitude (µV) x tempo (s). depois=False mostra o dado como veio."""
    pos = trial if d.hit[trial] else int(np.flatnonzero(d.hit)[0])    # se o trial não for hit, usa o primeiro hit
    X = d.X_filt if depois else d.X_raw
    s0 = int(round(PRE_S * FS)) + LATENCY_SAMPLES                     # início da janela de análise
    t = np.arange(EVENT_SAMPLES) / FS
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    for i, (ax, c) in enumerate(zip(axes.ravel(), EVENT_CHANNELS)):
        ax.plot(t, X[pos, d.ch.index(c), s0:s0 + EVENT_SAMPLES], color="red", lw=1.5)
        ax.set_title(f"Canal: {c}"); ax.grid(True, ls="--", alpha=.5)
        if i % 2 == 0: ax.set_ylabel("Amplitude (µV)")
        if i >= 6: ax.set_xlabel("Tempo (s)")
    quando = f"depois ({REF_MODE} + {BP_LOW:g}-{BP_HIGH:g} Hz)" if depois else "antes (dataset como veio)"
    fig.suptitle(f"Único Evento ('hit') - 8 Canais Isolados - {quando}\nS{d.n}, trial {pos}, alvo {d.freqs[d.labels[pos]]:.1f} Hz", fontsize=13)
    save_fig(fig, f"S{d.n}_evento_{'depois' if depois else 'antes'}")

def plot_hits_misses(d):
    """SNR ampla na frequência-alvo (dB) por canal occipital, hit x miss. À direita, o SNR relativo à média do PRÓPRIO alvo:
    como alvos de frequência baixa têm SNR maior e acertam mais, isso separa o efeito do hit do efeito da frequência."""
    snr_c = d.snr_w.copy()
    for k in np.unique(d.labels):                                  # subtrai a média dos 4 trials do mesmo alvo
        i = d.labels == k; snr_c[i] -= snr_c[i].mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2)); x = np.arange(len(d.occ))
    for ax, S, tit in ((axes[0], d.snr_w, "SNR ampla (dB)"), (axes[1], snr_c, "SNR ampla relativa ao próprio alvo (dB)")):
        for off, sel, col, nm in ((-.18, d.hit, "tab:green", "hit"), (.18, ~d.hit, "tab:red", "miss")):
            if sel.any():
                bp = ax.boxplot([S[sel, c] for c in d.occ], positions=x + off, widths=.3, patch_artist=True, showfliers=False)
                for bx in bp["boxes"]: bx.set_facecolor(col); bx.set_alpha(.5)
                ax.plot([], [], color=col, lw=6, alpha=.5, label=f"{nm} (n={sel.sum()})")
        ax.set_xticks(x); ax.set_xticklabels([d.ch[c] for c in d.occ]); ax.set_ylabel(tit); ax.legend()
    axes[0].set_title("Bruto"); axes[1].set_title("Controlado pela frequência do alvo")
    fig.suptitle(f"S{d.n} - hits x misses por canal (CCA, janela {HIT_WINDOW:g} s)", fontsize=13)
    save_fig(fig, f"S{d.n}_hits_misses")

log("ETAPA 3 - Visualizações")
log(f"3.1 CCA (hits/misses) e SNR de {len(data)} sujeitos")
for k, n in enumerate(data, 1):
    d = classify(data[n])
    log(f"[{k}/{len(data)}] S{n}: acerto CCA " + ", ".join(f"{w:g}s {a:.0%}" for w, a in d.acc.items()) +
        f" | BCI quotient {d.bci_q:.0f}")
viz_n = VIZ_SUBJECT if VIZ_SUBJECT in data else int(np.random.default_rng().choice(list(data)))
log(f"3.2 Figuras do S{viz_n} ({'sorteado' if VIZ_SUBJECT not in data else 'escolhido'})")
dv = preprocess(load_data(viz_n, index[viz_n]), keep_full=True)     # recarrega só este sujeito, com o epoch inteiro
for k in ("hit", "rho", "acc", "itr", "snr_w", "snr_n", "bci_q"):  # resultados do CCA/SNR já calculados acima
    setattr(dv, k, getattr(data[viz_n], k))
plot_event(dv, SAMPLE_TRIAL, depois=False)
plot_event(dv, SAMPLE_TRIAL, depois=True)
plot_hits_misses(dv)
del dv; gc.collect()
log("Etapa 3 concluída")


# %% [4] ETAPA 4 - EXTRAÇÃO DE CARACTERÍSTICAS ----------------------------------
def extract_features(X):
    """FMD/FMN (espectro de potência) e MMDF/MMNF (espectro de amplitude) em FEATURE_BAND, por trial e canal."""
    kw = dict(sfreq=FS, fmin=FEATURE_BAND[0], fmax=FEATURE_BAND[1], n_fft=max(4 * FS, X.shape[-1]), verbose=False)
    p, f = psd_array_welch(X, n_per_seg=FS, n_overlap=FS // 2, window="hann", **kw)
    a = np.sqrt(psd_array_welch(X, n_per_seg=X.shape[-1], n_overlap=0, window="hann", **kw)[0])
    med = lambda s: f[(np.cumsum(s, -1) >= s.sum(-1, keepdims=True) / 2).argmax(-1)]
    return {"FMD": med(p), "FMN": (p * f).sum(-1) / p.sum(-1), "MMDF": med(a), "MMNF": (a * f).sum(-1) / a.sum(-1)}

def feature_input(d):
    """Sinal e janela usados nas features: FEATURE_SIGNAL, primeiros FEATURE_WINDOW_S segundos (igual para todos os sujeitos)."""
    X = d.X_stim if FEATURE_SIGNAL == "filtrado" else d.X_nat
    return X[..., :int(round(FEATURE_WINDOW_S * FS))].astype(np.float64)

def save_subject(d, feats):
    """Salva S{n}_features.csv.gz (um registro por trial e canal) e acrescenta o resumo do sujeito em resumo.csv."""
    nt, nc = len(d.labels), len(d.ch)
    if MASK_BAD_CHANNELS:
        feats = {k: np.where(d.bad[None, :], np.nan, v) for k, v in feats.items()}   # canais ruins -> NaN
    pd.DataFrame({"subject": d.n, "trial": np.repeat(d.meta["trial"], nc), "bloco": np.repeat(d.blocks, nc),
                  "alvo_hz": np.repeat(d.freqs[d.labels], nc), "hit": np.repeat(d.hit, nc),
                  "artefato": np.repeat(d.artifact, nc), "canal": np.tile(d.ch, nt), "canal_ruim": np.tile(d.bad, nt),
                  **{k: v.ravel() for k, v in feats.items()}}
                 ).to_csv(OUT_DIR / f"S{d.n}_features.csv.gz", index=False, float_format="%.5g")
    best = max(d.itr, key=d.itr.get)
    row = {"subject": d.n, "acc_hit_window": d.hit.mean(), "best_itr_bpm": d.itr[best], "best_window_s": best,
           "snr_wide_occ_db": np.nanmean(d.snr_w[:, d.occ]), "snr_narrow_occ_db": np.nanmean(d.snr_n[:, d.occ]),
           "bci_quotient": d.bci_q, "n_artifact_trials": int(d.artifact.sum()),
           "bad_channels": " ".join(c for c, b in zip(d.ch, d.bad) if b)}
    p = OUT_DIR / "resumo.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    pd.concat([old[old["subject"] != d.n] if len(old) else old, pd.DataFrame([row])]).sort_values("subject").to_csv(p, index=False)

log(f"ETAPA 4 - Extração de características de {len(data)} sujeitos")
(OUT_DIR / "resumo.csv").unlink(missing_ok=True)
with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:     # registra de onde vieram os valores
    json.dump({k: globals()[k] for k in ("BP_LOW", "BP_HIGH", "BP_ORDER", "REF_MODE", "REF_EXCLUDE", "LATENCY_SAMPLES",
               "FEATURE_BAND", "FEATURE_WINDOW_S", "FEATURE_SIGNAL", "MASK_BAD_CHANNELS", "HIT_WINDOW", "CCA_WINDOWS")}, f, indent=1)
for k, n in enumerate(data, 1):
    d = data[n]
    save_subject(d, extract_features(feature_input(d)))
    log(f"[{k}/{len(data)}] S{n}: 4 features x {len(d.ch)} canais x {len(d.labels)} trials salvos "
        f"({int(d.bad.sum())} canais ruins mascarados)" if MASK_BAD_CHANNELS else f"[{k}/{len(data)}] S{n}: salvo")
r = pd.read_csv(OUT_DIR / "resumo.csv")
log(f"Concluído. {len(r)} sujeitos em {OUT_DIR}/resumo.csv | acerto médio {r['acc_hit_window'].mean():.1%} | "
    f"ITR máx. médio {r['best_itr_bpm'].mean():.1f} bpm")
