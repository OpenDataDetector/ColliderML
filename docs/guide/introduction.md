# Introduction to ColliderML

ColliderML is a machine learning library for high-energy physics (HEP) data analysis: accessing, processing, and analyzing large particle physics datasets.

## Capabilities

HEP datasets are large, distributed across multiple sites, and stored in domain-specific formats requiring parallel I/O and integrity checks. ColliderML provides:

| Area | Features |
| :-- | :-- |
| Data access | Parallel downloads, resumable transfers, automatic retries with exponential backoff, progress tracking and status reporting |
| HEP formats | Native ROOT support, XRootD integration for CERN data access, unified interface across HEP formats |
| ML workflows | Particle-physics utilities, integration with ML frameworks, dataset preparation and preprocessing |
| Visualization | Interactive plotting, physics-specific visualizations, analysis result plots |

## Design principles

- Performance on large-scale physics data
- Error handling and data integrity checks
- Clean API design
- Extensibility and customization

## See also

- [Installation Guide](./installation.md): install ColliderML
- [Quick Start](./quickstart.md): first steps with the library
- [Library Overview](/library/overview): loading, exploding, and physics utilities