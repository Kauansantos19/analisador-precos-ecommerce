from pathlib import Path
import numpy as np
import pandas as pd

JANELA_HISTORICO = 3
BASE_DIR = Path(__file__).resolve().parent
DADOS_DIR = BASE_DIR / "dados"
CSV_PATH = DADOS_DIR / "historico_precos.csv"


def criar_base_exemplo(caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    dados = [
        {"data": "2026-01-05", "produto": "Monitor 24", "preco_de": 1299.0, "preco_atual": 1199.0},
        {"data": "2026-01-12", "produto": "Monitor 24", "preco_de": 1299.0, "preco_atual": 1150.0},
        {"data": "2026-01-19", "produto": "Monitor 24", "preco_de": 1299.0, "preco_atual": 999.0},
        {"data": "2026-01-26", "produto": "Monitor 24", "preco_de": 1299.0, "preco_atual": 1180.0},
        {"data": "2026-01-05", "produto": "Teclado Mecanico", "preco_de": 450.0, "preco_atual": 420.0},
        {"data": "2026-01-12", "produto": "Teclado Mecanico", "preco_de": 450.0, "preco_atual": 390.0},
        {"data": "2026-01-19", "produto": "Teclado Mecanico", "preco_de": 450.0, "preco_atual": 310.0},
        {"data": "2026-01-26", "produto": "Teclado Mecanico", "preco_de": 450.0, "preco_atual": 350.0},
    ]
    pd.DataFrame(dados).to_csv(caminho, index=False)
    print(f"Base de exemplo criada em: {caminho}")


def carregar_e_preparar(caminho: Path) -> pd.DataFrame:
    if not caminho.exists():
        criar_base_exemplo(caminho)

    df = pd.read_csv(caminho)
    df["data"] = pd.to_datetime(df["data"])
    df["preco_de"] = pd.to_numeric(df["preco_de"], errors="coerce")
    df["preco_atual"] = pd.to_numeric(df["preco_atual"], errors="coerce")

    df = df.dropna(subset=["produto", "data", "preco_de", "preco_atual"]).copy()
    df = df.sort_values(["produto", "data"]).reset_index(drop=True)
    return df


def calcular_metricas_preco(df: pd.DataFrame, janela: int = JANELA_HISTORICO) -> pd.DataFrame:
    df = df.copy()

    df["media_janela_anterior"] = (
        df.groupby("produto")["preco_atual"]
        .transform(lambda s: s.shift(1).rolling(janela, min_periods=1).mean())
    )

    df["preco_referencia_real"] = np.minimum(
        df["preco_de"],
        df["media_janela_anterior"].fillna(df["preco_de"]),
    )

    mask_ref = df["preco_referencia_real"] > 0
    desconto_bruto = (
        (df["preco_referencia_real"] - df["preco_atual"])
        / df["preco_referencia_real"].where(mask_ref)
    ) * 100

    df["desconto_real_pct"] = desconto_bruto.fillna(0.0).clip(lower=0.0)
    df["economia_pontual"] = (df["preco_referencia_real"] - df["preco_atual"]).clip(lower=0.0)
    df["economia_acumulada"] = df.groupby("produto")["economia_pontual"].cumsum()

    return df


def main() -> None:
    df = carregar_e_preparar(CSV_PATH)
    df_resultado = calcular_metricas_preco(df, JANELA_HISTORICO)

    colunas = [
        "data",
        "produto",
        "preco_de",
        "preco_atual",
        "preco_referencia_real",
        "desconto_real_pct",
        "economia_pontual",
        "economia_acumulada",
    ]
    print("\n--- Historico com desconto real ---")
    print(df_resultado[colunas].to_string(index=False))

    resumo = (
        df_resultado.groupby("produto", as_index=False)
        .agg(
            registros=("preco_atual", "count"),
            ultimo_preco=("preco_atual", "last"),
            desconto_medio_pct=("desconto_real_pct", "mean"),
            economia_total=("economia_pontual", "sum"),
        )
    )
    print("\n--- Resumo por produto ---")
    print(resumo.to_string(index=False))


if __name__ == "__main__":
    main()