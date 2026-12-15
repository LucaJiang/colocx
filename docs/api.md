# API Reference

All functions are available from the top-level package, `import colocx as coloc`.
Indices are zero based.

## Colocalization

```{eval-rst}
.. autofunction:: colocx.block
.. autofunction:: colocx.block_coloc
.. autofunction:: colocx.abf
.. autofunction:: colocx.susie
.. autofunction:: colocx.susie_bf
.. autofunction:: colocx.bf_bf
.. autofunction:: colocx.signals
```

## Results

```{eval-rst}
.. autoclass:: colocx.ColocResult
   :members: nsnps, plot, as_dict
.. autoclass:: colocx.BlockColocResult
   :members: summary, plot
```

## Fine-mapping and SuSiE

```{eval-rst}
.. autofunction:: colocx.process_dataset
.. autofunction:: colocx.finemap_abf
.. autofunction:: colocx.finemap_bf
.. autofunction:: colocx.finemap_signals
.. autofunction:: colocx.credible_sets
.. autofunction:: colocx.runsusie
.. autofunction:: colocx.annotate_susie
.. autofunction:: colocx.sdY_est
```

## Dataset diagnostics

```{eval-rst}
.. autofunction:: colocx.check_dataset
.. autofunction:: colocx.check_alignment
.. autofunction:: colocx.findends
.. autofunction:: colocx.subset_dataset
```

## Prior sensitivity

```{eval-rst}
.. autofunction:: colocx.sensitivity
```

## Plotting

```{eval-rst}
.. autofunction:: colocx.plot
.. autofunction:: colocx.plot_coloc
.. autofunction:: colocx.plot_dataset
.. autofunction:: colocx.plot_datasets
.. autofunction:: colocx.plot_extended_datasets
```
