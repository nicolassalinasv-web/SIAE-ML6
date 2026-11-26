from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from base import SEED, IsolationForest, Pipeline, StandardScaler, datos_segmentacion, np, pd


def main():
    originales = datos_segmentacion()
    rng = np.random.default_rng(SEED)
    agregados = pd.DataFrame(rng.uniform(-12, 12, size=(12, 2)), columns=originales.columns)
    datos = pd.concat([originales, agregados], ignore_index=True)
    print(f'Semilla {SEED} | filas {len(datos)} | originales {len(originales)} | inyectadas {len(agregados)}')
    referencia = None
    for contamination, arboles in [(0.04, 100), (0.02, 100), (0.08, 100), (0.04, 200)]:
        pipeline = Pipeline([
            ('escala', StandardScaler()),
            ('modelo', IsolationForest(contamination=contamination, n_estimators=arboles, random_state=SEED)),
        ])
        marcas = pipeline.fit(datos).predict(datos)
        indices = set(datos.index[marcas == -1])
        if referencia is None:
            referencia = indices
        inyectadas = sum(i >= len(originales) for i in indices)
        print(f'{contamination:.2f} | {arboles} | alertas {len(indices)} | inyectadas {inyectadas} | originales {len(indices)-inyectadas} | nuevas {len(indices-referencia)} | retiradas {len(referencia-indices)}')
        print('Indices:', sorted(indices))


if __name__ == '__main__':
    main()
