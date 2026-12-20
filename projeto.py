import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ================= CONFIGURAÇÕES (AJUSTE APÓS VER A EDA) =================
ARQUIVO_CSV = "ndt_tests_corrigido.csv"
COL_GRUPO = "client"   # "client" ou "server" (use o mesmo na Parte 1 e Parte 2)
GRUPO_A = "client01"   # troque após olhar eda_clientes.csv / eda_servidores.csv
GRUPO_B = "client13"
NT = 1000              # número fixo de pacotes por teste (sugestão do enunciado)
ALFA = 0.05            # nível de significância dos testes LRT
# =========================================================================

def q90(s): return s.quantile(0.90)
def q95(s): return s.quantile(0.95)
def q99(s): return s.quantile(0.99)

# 1. CARREGAR DADOS E ANÁLISE EXPLORATÓRIA (EDA)
df = pd.read_csv(ARQUIVO_CSV)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["dl_mbps"] = df["download_throughput_bps"] / 1e6  # bps -> Mbps
df["ul_mbps"] = df["upload_throughput_bps"] / 1e6

cols = ["dl_mbps", "ul_mbps", "rtt_download_sec", "rtt_upload_sec", "packet_loss_percent"]
n_antes = len(df)
df = df[(df[cols] >= 0).all(axis=1)].copy()
print(f"Linhas removidas (< 0): {n_antes - len(df)} | Restantes: {len(df)}")
eh_pct = df["packet_loss_percent"].max() > 1

print("=== VISAO GERAL DO DATASET ===")
print(f"Periodo: {df['timestamp'].min()} ate {df['timestamp'].max()}")
print(f"Linhas: {len(df)} | Clientes: {df['client'].nunique()} | Servidores: {df['server'].nunique()}")
print("Valores nulos por coluna:\n", df[cols + ["client", "server"]].isna().sum())
print(f"Faixa packet_loss_percent: {df['packet_loss_percent'].min()} a {df['packet_loss_percent'].max()} (em %? {eh_pct})")

def resumo(grupo):
    return df.groupby(grupo)[cols].agg(["count", "mean", "median", "var", "std", q90, q95, q99])

tab_cli = resumo("client")
tab_srv = resumo("server")
tab_cli.to_csv("eda_clientes.csv")
tab_srv.to_csv("eda_servidores.csv")

print("\n=== ESTATISTICAS POR CLIENTE (salvo em eda_clientes.csv) ===")
for c in cols:
    print(f"\n-- {c} --")
    print(tab_cli[c].round(5).to_string())

print("\n=== ESTATISTICAS POR SERVIDOR (salvo em eda_servidores.csv) ===")
for c in cols:
    print(f"\n-- {c} --")
    print(tab_srv[c].round(5).to_string())

# Seleciona os dois grupos escolhidos
dA = df[df[COL_GRUPO] == GRUPO_A].dropna(subset=cols)
dB = df[df[COL_GRUPO] == GRUPO_B].dropna(subset=cols)
if dA.empty or dB.empty:
    raise ValueError(f"Grupo nao encontrado! Opcoes em '{COL_GRUPO}': {sorted(df[COL_GRUPO].dropna().unique())}")

# Gráficos exploratórios: histograma e boxplot das 5 variáveis
fig, ax = plt.subplots(5, 2, figsize=(11, 16))
for i, c in enumerate(cols):
    ax[i, 0].hist(dA[c], bins=25, alpha=0.6, label=GRUPO_A)
    ax[i, 0].hist(dB[c], bins=25, alpha=0.6, label=GRUPO_B)
    ax[i, 0].set_title(f"Histograma: {c}")
    ax[i, 0].legend()
    ax[i, 1].boxplot([dA[c], dB[c]], tick_labels=[GRUPO_A, GRUPO_B])
    ax[i, 1].set_title(f"Boxplot: {c}")
plt.tight_layout()
plt.savefig("eda_5variaveis.png", dpi=150)
plt.close(fig)

# Scatter plot (par relevante: RTT download vs Throughput download)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(dA["rtt_download_sec"], dA["dl_mbps"], s=14, alpha=0.5, label=GRUPO_A)
ax.scatter(dB["rtt_download_sec"], dB["dl_mbps"], s=14, alpha=0.5, label=GRUPO_B)
ax.set_xlabel("RTT Download (s)")
ax.set_ylabel("Download Throughput (Mbps)")
ax.set_title(f"Scatter Plot: RTT vs Throughput Download ({GRUPO_A} vs {GRUPO_B})")
ax.legend()
plt.tight_layout()
plt.savefig("eda_scatter.png", dpi=150)
plt.close(fig)

# 2. MLE + DIAGNÓSTICOS GRÁFICOS + INFERÊNCIA BAYESIANA (TREINO 70% / TESTE 30%)
div_perda = 100.0 if eh_pct else 1.0
print("\n=== MODELAGEM: MLE E BAYES (70% TREINO / 30% TESTE) ===")

for nome, d in [(GRUPO_A, dA), (GRUPO_B, dB)]:
    tr = d.sample(frac=0.7, random_state=42)
    te = d.drop(tr.index)
    fig, ax = plt.subplots(5, 2, figsize=(11, 18))
    print(f"\n--- {nome} (n_total={len(d)}, n_treino={len(tr)}, n_teste={len(te)}) ---")

    for i, c in enumerate(cols):
        if "rtt" in c:
            # Modelo Normal-Normal | Prior: mu ~ N(0, 1)
            v, v_tr, v_te = d[c].values, tr[c].values, te[c].values
            mu_mle, s2_mle = v.mean(), v.var(ddof=0)
            g = np.linspace(v.min(), v.max(), 250)
            ax[i, 0].hist(v, bins=25, density=True, alpha=0.6, label="Dados")
            ax[i, 0].plot(g, stats.norm.pdf(g, mu_mle, np.sqrt(s2_mle)), "r", lw=2, label="Normal MLE")
            ax[i, 0].legend()
            stats.probplot(v, dist="norm", sparams=(mu_mle, np.sqrt(s2_mle)), plot=ax[i, 1])

            mu0, tau0_2 = 0.0, 1.0
            tau_n2 = 1.0 / (1.0 / tau0_2 + len(v_tr) / s2_mle)
            mu_n = tau_n2 * (mu0 / tau0_2 + len(v_tr) * v_tr.mean() / s2_mle)
            print(f"[{c}] Normal-Normal | MLE_total: mu={mu_mle:.5f}, s2={s2_mle:.6f}")
            print(f"    MLE_tr: mu={v_tr.mean():.5f} | Bayes: mu_n={mu_n:.5f}, tau_n2={tau_n2:.7f}")
            print(f"    Preditiva: E={mu_n:.5f}, Var={s2_mle + tau_n2:.6f} | Teste: media={v_te.mean():.5f}, var={v_te.var(ddof=0):.6f}")

        elif "mbps" in c:
            # Modelo Gama-Gama | Prior: beta ~ Gamma(1, 1)
            v = d[c][d[c] > 0].values
            v_tr = tr[c][tr[c] > 0].values
            v_te = te[c][te[c] > 0].values
            k_mle, _, scale_mle = stats.gamma.fit(v, floc=0)
            beta_mle = 1.0 / scale_mle
            g = np.linspace(v.min(), v.max(), 250)
            ax[i, 0].hist(v, bins=25, density=True, alpha=0.6, label="Dados")
            ax[i, 0].plot(g, stats.gamma.pdf(g, a=k_mle, scale=scale_mle), "r", lw=2, label="Gamma MLE")
            ax[i, 0].legend()
            stats.probplot(v, dist="gamma", sparams=(k_mle, 0, scale_mle), plot=ax[i, 1])

            a0, b0 = 1.0, 1.0
            an, bn = a0 + len(v_tr) * k_mle, b0 + v_tr.sum()
            e_beta = an / bn
            e_pred = k_mle * bn / (an - 1) if an > 1 else np.nan
            v_pred = k_mle * (k_mle + an - 1) * bn**2 / ((an - 1)**2 * (an - 2)) if an > 2 else np.nan
            print(f"[{c}] Gama-Gama | MLE_total: k={k_mle:.4f}, beta={beta_mle:.5f}, media={v.mean():.3f}")
            print(f"    MLE_tr: beta={k_mle / v_tr.mean():.5f} | Bayes: Gamma(an={an:.2f}, bn={bn:.2f}), E[beta]={e_beta:.5f}")
            print(f"    Preditiva: E={e_pred:.3f}, Var={v_pred:.3f} | Teste: media={v_te.mean():.3f}, var={v_te.var(ddof=0):.3f}")

        else:
            # Modelo Beta-Binomial | Prior: p ~ Beta(1, 1)
            x = np.round((d[c] / div_perda).clip(0, 1) * NT).values
            x_tr = np.round((tr[c] / div_perda).clip(0, 1) * NT).values
            x_te = np.round((te[c] / div_perda).clip(0, 1) * NT).values
            p_mle = x.sum() / (len(x) * NT)
            p_tr_mle = x_tr.sum() / (len(x_tr) * NT)
            ks = np.arange(int(x.min()), int(x.max()) + 1)
            ax[i, 0].hist(x, bins=25, density=True, alpha=0.6, label="Dados (contagem)")
            ax[i, 0].plot(ks, stats.binom.pmf(ks, NT, p_mle), "r.", ms=4, label="Binomial MLE")
            ax[i, 0].legend()
            if 0 < p_mle < 1 and x.std() > 0:
                stats.probplot(x, dist="binom", sparams=(NT, p_mle), plot=ax[i, 1])
            else:
                ax[i, 1].text(0.5, 0.5, "Dados degenerados\n(QQ-plot indisponivel)", ha="center", va="center")

            a0, b0 = 1.0, 1.0
            an = a0 + x_tr.sum()
            bn = b0 + (len(x_tr) * NT - x_tr.sum())
            p_bayes = an / (an + bn)
            e_pred_x = NT * p_bayes
            v_pred_x = NT * an * bn * (an + bn + NT) / ((an + bn)**2 * (an + bn + 1))
            print(f"[{c}] Beta-Binomial (nt={NT}) | MLE_total: p={p_mle:.5f}")
            print(f"    MLE_tr: p={p_tr_mle:.5f} | Bayes: Beta(an={an:.0f}, bn={bn:.0f}), E[p]={p_bayes:.5f}")
            print(f"    Preditiva (contagem): E={e_pred_x:.2f}, Var={v_pred_x:.2f} | Teste: media={x_te.mean():.2f}, var={x_te.var(ddof=0):.2f}")
            print(f"    Preditiva (fracao):   E={p_bayes:.5f} | Teste: fracao_media={x_te.mean()/NT:.5f}")

        ax[i, 0].set_title(f"{nome} - Ajuste: {c}")
        ax[i, 1].set_title(f"{nome} - QQ-plot: {c}")

    plt.tight_layout()
    plt.savefig(f"diagnosticos_{nome}.png", dpi=150)
    plt.close(fig)

# 3. PARTE 2: TESTES DE RAZÃO DE VEROSSIMILHANÇA (LRT)
crit = stats.chi2.ppf(1 - ALFA, df=1)
print(f"\n=== PARTE 2: TESTES LRT ({GRUPO_A} vs {GRUPO_B}, alfa={ALFA}, crit={crit:.4f}) ===")

for c in ["dl_mbps", "ul_mbps"]:
    yA = dA[c][dA[c] > 0].values
    yB = dB[c][dB[c] > 0].values
    y_all = np.concatenate([yA, yB])
    k_lrt, _, _ = stats.gamma.fit(y_all, floc=0)
    W = 2 * k_lrt * (len(yA) * np.log(y_all.mean() / yA.mean()) + len(yB) * np.log(y_all.mean() / yB.mean()))
    pval = stats.chi2.sf(W, df=1)
    print(f"[Gamma LRT - {c}] nA={len(yA)}, yA={yA.mean():.3f} | nB={len(yB)}, yB={yB.mean():.3f} | y_geral={y_all.mean():.3f}, k={k_lrt:.4f}")
    print(f"    W_obs={W:.4f} | crit={crit:.4f} | p-valor={pval:.3e} | Rejeita H0? {W > crit}")

for c in ["rtt_download_sec", "rtt_upload_sec"]:
    rA, rB = dA[c].values, dB[c].values
    s2_lrt = np.concatenate([rA, rB]).var(ddof=0)
    W = (1.0 / s2_lrt) * (len(rA) * len(rB) / (len(rA) + len(rB))) * (rA.mean() - rB.mean())**2
    pval = stats.chi2.sf(W, df=1)
    print(f"[Normal LRT - {c}] nA={len(rA)}, rA={rA.mean():.5f} | nB={len(rB)}, rB={rB.mean():.5f} | sigma2={s2_lrt:.6f}")
    print(f"    W_obs={W:.4f} | crit={crit:.4f} | p-valor={pval:.3e} | Rejeita H0? {W > crit}")

print("\nPronto! Arquivos gerados: eda_clientes.csv, eda_servidores.csv, eda_5variaveis.png, eda_scatter.png, diagnosticos_<grupo>.png")