---
title: Detector & Events
---

# Detector and event display

ColliderML simulates the Open Data Detector (ODD), an open HL-LHC-class detector.

## The Open Data Detector

![The full Open Data Detector: tracker, calorimeters and muon system in a cutaway view](/detector/detector-full.jpg)

*The full ODD: silicon tracker at the core, electromagnetic and hadronic
calorimeters (cream), surrounded by the muon system.*

![The ODD silicon tracker: pixel and strip layers, barrel and endcaps](/detector/detector-tracker.jpg)

*The silicon tracker: pixel and short/long-strip layers across barrel and
endcaps, where `tracker_hits` are recorded.*

![The ODD calorimeter and solenoid in cross-section](/detector/detector-calo.jpg)

*The calorimeter and solenoid in cross-section: EM and hadronic
calorimeters producing the `calo_hits` energy deposits.*

## Simulated event

A ttbar event from `ttbar_pu0`, rendered in the browser: reconstructed
tracks, calorimeter energy deposits, raw tracker hits, and clustered
jets (anti-k<sub>T</sub>, R = 0.4). Drag to orbit, scroll to zoom; use the
controls to switch events and toggle layers.

<EventDisplay />

::: tip Powered by hep-viz
The event display embeds [hep-viz](https://github.com/FinnbarWilson/hep-viz)
(F. Wilson & G. Facini, UCL; [10.5281/zenodo.18387794](https://doi.org/10.5281/zenodo.18387794),
MIT), a Three.js HEP event display for ColliderML data. It runs client-side
over pre-exported events with no backend. To view a local dataset,
`pip install hep-viz` and run `hep-viz view <data-dir>`.
:::

## Citing hep-viz

If you use the event display, cite hep-viz:

```bibtex
@software{hepviz,
  author    = {Wilson, Finnbar and Facini, Gabriel},
  title     = {hep-viz},
  version   = {0.1.5},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.18387794},
  url       = {https://doi.org/10.5281/zenodo.18387794}
}
```

::: info Credits
Detector renders: the [Open Data Detector](https://github.com/OpenDataDetector/OpenDataDetector) project.
:::
