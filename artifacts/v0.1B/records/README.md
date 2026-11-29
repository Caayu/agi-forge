# Registros da v0.1B — revisões

| Revisão | Onde | Registro | Diagnóstico anatômico | Situação |
|---|---|---|---|---|
| r1 | ao lado de cada GLB: `artifacts/v0.1B/characters/<id>/<id>.record.json` e `artifacts/v0.1B/variants/<id>/<id>.record.json` | 0.2.0 | `known_cause` em texto livre | **Histórico**, preservado byte a byte (sha256 em `tests/golden.json`, `v0.1B-historical-records`). O texto das comissuras labiais ("height <= 0.22 … absent from 0.24 up") está **incorreto como regra geral**: foi observado só aos 30 anos |
| r2 | [`diagnosis-r2/<id>.record.json`](diagnosis-r2/) | 0.2.1 | `diagnosis` estruturado: classificação, item do backlog, fatores investigados, condições observadas, hipótese e status de generalização; `anatomy_qc.diagnostic_revision = agi-forge.anatomy-diagnosis.r2` | **Atual**. É o registro que `agi-forge character generate` produz hoje para essas specs |

Entre r1 e r2 mudam **somente** `schema_version` e o bloco `anatomy_qc` (texto do diagnóstico e o campo de revisão). As contagens medidas (interseções, regiões, dobras, ângulos), a spec, a geometria (`geometry_sha256`), os dois GLBs e seus hashes são idênticos. O teste `test_historical_records_preserved_and_superseded_only_in_diagnosis` garante isso.

Os registros r2 foram gerados com `generate_batch` num diretório temporário (`out/r2`); só os `.record.json` foram copiados para cá. Os GLBs regenerados tinham hashes idênticos aos versionados e foram descartados. O campo volátil `output_dir` aponta para esse diretório temporário.
