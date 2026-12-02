# PerturbContextEval naming and compatibility

The framework is named **PerturbContextEval**. The current accompanying manuscript title is **A unified framework for evaluating text representations of perturbation context**.

| Interface | Current name | Compatibility name |
|---|---|---|
| Installable distribution | `perturbcontexteval` | The earlier distribution is an archived release |
| Python import | `perturbcontexteval` | `perturbcontextalign` |
| Command | `perturbcontexteval` | `perturbcontextalign` |

Both Python imports expose the same classes, encoder/evaluator registries and numerical modules. The existing implementation remains under `perturbcontextalign/`; the primary namespace is a thin compatibility-preserving entry point. Kernel-source paths in provenance records therefore retain their original paths. This name change does not change metric calculations, cohort rules, model inputs or frozen scientific results.

Run the current entry point with:

```bash
perturbcontexteval evaluate examples/synthetic_implementation_fixture/config.json --output new_report
```

`python -m perturbcontexteval` and the original `python -m perturbcontextalign` entry points are both supported. Reports record the installed `perturbcontexteval` distribution version.

The GitHub URL retained in project and citation metadata is the existing repository address. A renamed public repository or new version link will be recorded after the actual upload. Historical validation reports retain their original name, date and scope.
