# SCORR datasets

The comparison, ablation and sensitivity experiments share 24 benchmark networks. Two additional transport networks pair facility locations with observed passenger volumes. All graphs are simple and undirected.

## Loading an instance

Run `./run.sh data` from the repository root to check graph sizes, file hashes, edges, costs and transport node indices. The [Python interface](__init__.py) uses the same identifiers as `--network`, `--cost` and `--ratio`.

```python
import data

n, edges = data.topology("arenas-meta")
edges, costs, budget = data.load("arenas-meta", "random_uniform", "0.05")
lcc, spent = data.evaluate("arenas-meta", "random_uniform", "0.05", [0])
print(n, len(edges), budget, lcc, spent)
```

`load()` returns the edge list, node costs and absolute budget. `evaluate()` checks node IDs, duplicate removals and budget feasibility, then returns the LCC size and actual cost.

## File formats

All paths are relative to `data/`. Node IDs run from `0` to `N-1`. Add all `N` nodes before inserting edges to retain isolated nodes.

| Path | Contents |
| --- | --- |
| [index.csv](index.csv) | One row per network and cost model, including node and edge counts and SHA-256 checksums. Unit costs are generated on demand. |
| `networks/<network>.npz` and `transport/networks/<network>.npz` | Scalar `n` and integer array `edges` of shape `(M, 2)`, one row per undirected edge. |
| `costs/<cost>/<network>.npy` and `transport/costs/<cost>/<network>.npy` | A fixed vector of length `N`. Entry `i` is the cost of node `i`. |
| `transport/nodes/<network>.csv` | Internal `node`, source identifiers, `raw_cost` and `normalized_cost`. |
| `transport/coordinates/<network>.csv` | Latitude, longitude, source and matching rule, joined by `node`. |
| `transport/maps/*.geojson` | Contextual boundary polygons for Figures 8, 9, D.1 and D.2. These do not determine graph edges. |

## Benchmark networks

The order follows Table 1. Each network has six instances: three cost models and two budgets.

| Domain | Network | Nodes | Edges |
| --- | --- | ---: | ---: |
| Biological | `foodweb-baydry` | 128 | 2,106 |
| Biological | `foodweb-baywet` | 128 | 2,075 |
| Biological | `maayan-foodweb` | 183 | 2,434 |
| Biological | `dimacs10-celegansneural` | 297 | 2,148 |
| Biological | `arenas-meta` | 453 | 2,025 |
| Biological | `maayan-figeys` | 2,239 | 6,432 |
| Information | `econ-wm1` | 260 | 2,389 |
| Information | `dimacs10-polblogs` | 1,224 | 16,715 |
| Information | `web-EPA` | 4,271 | 8,909 |
| Information | `subelj_jung-j_jung-j` | 6,120 | 50,290 |
| Information | `dblp-cite` | 12,591 | 49,620 |
| Information | `linux` | 30,837 | 213,217 |
| Information | `wordnet-words` | 146,005 | 656,999 |
| Social | `moreno_train_train` | 64 | 243 |
| Social | `corruption` | 309 | 3,281 |
| Social | `moreno_crime_projected` | 754 | 2,127 |
| Social | `librec-filmtrust-trust` | 874 | 1,309 |
| Social | `opsahl-ucsocial` | 1,899 | 13,838 |
| Social | `petster-hamster` | 2,426 | 16,631 |
| Social | `loc-gowalla` | 196,591 | 950,327 |
| Technological | `inf-USAir97` | 332 | 2,126 |
| Technological | `london_transport_multiplex_aggr` | 369 | 430 |
| Technological | `power-eris1176` | 1,176 | 8,688 |
| Technological | `eu-powergrid` | 1,467 | 1,817 |

### Costs and budgets

| `--cost` | Definition |
| --- | --- |
| `unit` | Each node costs one unit. |
| `random_uniform` | Independent uniform draws on (0, 1). The stored values are shared by every method and seed. |
| `degree_original_normalized` | Original node degree divided by the maximum degree of the original graph. Costs remain fixed throughout the search. |

`--ratio` is `0.05` or `0.10`. The absolute budget is this fraction of the sum of all node costs. Under unit costs, the maximum number of removals is the floor of the budget.

## Transport networks

| Network | Nodes | Edges | Costs and identifiers |
| --- | ---: | ---: | --- |
| `london` | 268 | 309 | Annualized station entries and exits in 2012. `source_id` identifies a reporting station; `source_topology_ids` identifies the original nodes mapped to it. |
| `airport` | 1,103 | 10,543 | Passenger arrivals plus departures in 2010. `airport_id` is the US Bureau of Transportation Statistics (BTS) identifier. |

These graphs have different node sets and indices from `london_transport_multiplex_aggr` and `inf-USAir97`. Do not interchange them.

`passengers` stores raw counts. `normalized` divides these counts by the network maximum. Final feasibility is checked in integer passenger counts. The budget limits the share of recorded traffic at closed facilities, not the share of individual passengers affected.

## Sources and attribution

- All 24 benchmark graphs come from the `dataset/` directory of [NetworkDismantling/review](https://github.com/NetworkDismantling/review) ([Artime et al., 2024](https://doi.org/10.1038/s42254-023-00676-y)). The `eu-powergrid` network derives from SciGRID data under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
- London: [De Domenico et al., 2014](https://doi.org/10.1073/pnas.1318469111), London Multiplex Transport Network, and Transport for London's *London Underground Performance Reports*, 2012 worksheet.
- Aviation: BTS *T-100 Segment (All Carriers)*, 2010, and BTS Master Coordinate records valid during 2010.
- London boundaries: *Local Authority Districts (December 2023) Boundaries UK BGC*, London districts only. Source: Office for National Statistics licensed under the [Open Government Licence v.3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Contains OS data © Crown copyright and database right 2023.
- World boundaries: [Natural Earth](https://www.naturalearthdata.com/), 1:110m Admin 0 Countries (public domain).
