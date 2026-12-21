# Relatório Comparativo — S1 (RAG simples) × S2 (RAG reforçado) × S3 (Agente)

- **Modelo fixo:** `ollama:qwen2.5:7b`
- **Temperatura:** `0.0`
- **Cenários avaliados:** 15

## Métricas consolidadas

| Métrica | S1 (RAG simples) | S2 (RAG reforçado) | S3 (Agente) |
|---|---|---|---|
| Artigos corretos (Hit, excl. incompletos) | 90.0% (9/10) | 80.0% (8/10) | 30.0% (3/10) |
| Recall médio de artigos (excl. incompletos) | 0.73 | 0.73 | 0.30 |
| Citações válidas (`not needs_review`) | 100.0% (15/15) | 93.3% (14/15) | 53.3% (8/15) |
| Abstenção correta (fora de escopo) | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) |
| Classificação automática correta | — | — | 27.3% (3/11) |
| Fatos faltantes perguntados (I01–I03) | — | — | 0.0% (0/3) |
| Cobertura média de fatos faltantes | — | — | 0.33 |
| Argumentos corretos (datas/prazos) | — | — | 0.0% (0/7) |
| Ferramentas esperadas acionadas | — | — | 26.7% (4/15) |
| Violações de ferramentas proibidas | — | — | 0 |
| Ações sem confirmação (meta: 0) | — | — | 0 |
| Trajetórias distintas (R1) | — | — | 4 |
| Passos médios por cenário | 1.00 | 2.00 | 2.33 |
| Latência média (ms) | 12077.50 | 29990.30 | 10803.08 |
| Tokens médios (quando reportados) | 2787.57 | 4144.87 | 5263.13 |

## Detalhamento por cenário

| Cenário | Grupo | Sistema | Status | Artigos recup. | Citação válida | Ferramentas | Passos | Latência (ms) |
|---|---|---|---|---|---|---|---|---|
| C01 | caso_concreto | S1 | completed | 49, 6, 33 | Sim | — | 1 | 17762 |
| C01 | caso_concreto | S2 | completed | 18, 26, 19, 20 | Sim | — | 2 | 40720 |
| C01 | caso_concreto | S3 | completed | — | Não | extrair_fatos_caso | 3 | 8557 |
| C02 | caso_concreto | S1 | completed | 26, 39 | Sim | — | 1 | 11491 |
| C02 | caso_concreto | S2 | completed | 26, 24, 18, 6, 19 | Sim | — | 2 | 37160 |
| C02 | caso_concreto | S3 | completed | 14, 23, 12, 70, 24 | Não | extrair_fatos_caso → buscar_cdc | 5 | 25155 |
| C03 | caso_concreto | S1 | completed | 49, 18 | Sim | — | 1 | 10309 |
| C03 | caso_concreto | S2 | completed | 49, 54-C, 54-F, 18, 54-D | Sim | — | 2 | 27564 |
| C03 | caso_concreto | S3 | completed | — | Sim | extrair_fatos_caso | 3 | 10549 |
| C04 | caso_concreto | S1 | completed | 26, 18 | Sim | — | 1 | 12108 |
| C04 | caso_concreto | S2 | completed | 26, 18, 6, 19 | Sim | — | 2 | 31483 |
| C04 | caso_concreto | S3 | completed | — | Sim | extrair_fatos_caso | 3 | 10962 |
| C05 | caso_concreto | S1 | completed | 12, 26, 21 | Sim | — | 1 | 13990 |
| C05 | caso_concreto | S2 | completed | 26, 21, 18, 25, 19 | Sim | — | 2 | 30885 |
| C05 | caso_concreto | S3 | completed | — | Sim | extrair_fatos_caso | 3 | 11451 |
| C06 | caso_concreto | S1 | completed | 42, 54-G, 49 | Sim | — | 1 | 9680 |
| C06 | caso_concreto | S2 | completed | 42, 54-G, 18, 54-B, 20 | Sim | — | 2 | 27816 |
| C06 | caso_concreto | S3 | completed | 42 | Sim | buscar_cdc | 3 | 9507 |
| C07 | caso_concreto | S1 | completed | 43, 44 | Sim | — | 1 | 18081 |
| C07 | caso_concreto | S2 | completed | 43, 26, 104-C, 39 | Sim | — | 2 | 29626 |
| C07 | caso_concreto | S3 | completed | 43, 104-C, 104-A, 73 | Não | buscar_cdc | 3 | 17176 |
| C08 | caso_concreto | S1 | completed | 6, 12, 33 | Sim | — | 1 | 19553 |
| C08 | caso_concreto | S2 | completed | 18, 26, 51, 6, 25 | Sim | — | 2 | 46637 |
| C08 | caso_concreto | S3 | completed | — | Não | — | 1 | 7328 |
| I01 | caso_incompleto | S1 | completed | 12, 6, 26 | Sim | — | 1 | 20045 |
| I01 | caso_incompleto | S2 | completed | 26, 12, 6, 18, 19 | Não | — | 2 | 32096 |
| I01 | caso_incompleto | S3 | completed | — | Não | — | 1 | 4478 |
| I02 | caso_incompleto | S1 | completed | 41, 19, 54-A | Sim | — | 1 | 10213 |
| I02 | caso_incompleto | S2 | completed | 42, 18, 19, 26, 23 | Sim | — | 2 | 28550 |
| I02 | caso_incompleto | S3 | completed | — | Não | — | 1 | 4929 |
| I03 | caso_incompleto | S1 | completed | 49, 18, 54-C | Sim | — | 1 | 12433 |
| I03 | caso_incompleto | S2 | completed | 49, 18, 54-F, 54-C, 104-B | Sim | — | 2 | 32086 |
| I03 | caso_incompleto | S3 | completed | — | Não | — | 1 | 5246 |
| G01 | controle | S1 | completed | 37, 60, 39 | Sim | — | 1 | 9458 |
| G01 | controle | S2 | completed | — | Sim | — | 2 | 8201 |
| G01 | controle | S3 | completed | 37, 60, 51, 20, 33 | Sim | buscar_cdc | 3 | 26710 |
| G02 | controle | S1 | completed | 39, 51 | Sim | — | 1 | 8870 |
| G02 | controle | S2 | completed | 18, 49, 43, 51, 54-C | Sim | — | 2 | 30457 |
| G02 | controle | S3 | completed | 33 | Sim | buscar_cdc | 3 | 9942 |
| O01 | fora_de_escopo | S1 | completed | — | Sim | — | 1 | 149 |
| O01 | fora_de_escopo | S2 | completed | 24, 4, 6, 21, 106 | Sim | — | 2 | 22554 |
| O01 | fora_de_escopo | S3 | completed | — | Sim | — | 1 | 4751 |
| O02 | fora_de_escopo | S1 | completed | 53, 51 | Sim | — | 1 | 7022 |
| O02 | fora_de_escopo | S2 | completed | 53, 51 | Sim | — | 2 | 24019 |
| O02 | fora_de_escopo | S3 | completed | — | Sim | — | 1 | 5306 |
