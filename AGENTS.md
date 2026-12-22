# AGENTS.md

## Purpose

`dhydro_tools` provides tools for visualizing, inspecting, analyzing and validating D-HYDRO models and simulation results.

Its functionality can be used through QGIS plugins, lightweight web viewers, notebooks and scripts.

The initial focus is on model inspection and analysis, not model generation or editing. Existing model generation workflows and source datasets remain authoritative.

Future extensions may support exporting reproducible model modifications as GIS datasets and Python code that can be applied to an existing D-HYDRO model.

## Architecture

- Separate model input, data processing, analysis, export and user interfaces.
- Keep the core Python package independent of user interface frameworks, including QGIS, Qt and web frameworks.
- Use HYDROLIB-core for reading D-HYDRO models wherever possible.
- Use open, interoperable data formats such as GeoPackage and NetCDF.
- Use styled GeoPackages for spatial model data and derived results where appropriate.
- Ensure exported datasets remain usable independently of any specific user interface.
- Read time-dependent simulation results directly from their original result files wherever possible.
- Treat original models as read-only.
- Preserve original model identifiers, relationships, units and coordinate reference systems.
- Prefer native functionality of the chosen user interface framework over custom implementations.
- Share data processing and analysis functionality across user interfaces.
- Keep components independently usable and testable.
- Avoid unnecessary abstractions and duplicate implementations.

## Development

- Use Pixi for reproducible development environments.
- Minimize dependencies and justify new ones.
- Keep user interface dependencies separate from core dependencies.
- Write readable Python code using descriptive, domain-specific names.
- Align public Python API names and usage patterns with the [Ribasim Python API](https://ribasim.org/reference/python/) for comparable workflows.
- Avoid hardcoded paths and project-specific assumptions.
- Test against small, representative D-HYDRO models.
- Test core functionality independently of user interfaces.

## Coding style

- Follow Python naming conventions: `snake_case` for functions and variables, `PascalCase` for classes, and a leading underscore for internal helpers and modules.
- Prefer `pathlib.Path` for file-system paths and path transformations.
- Keep imports grouped as standard library, third-party packages, then local modules.
- Keep core logic framework-independent and limit side effects to clear boundaries such as CLI and plugin entry points.
- Use concise docstrings for public behavior and add comments only where intent is not immediately obvious from the code.
- Raise explicit exceptions with actionable messages; avoid silent fallbacks in core logic.
- Use explicit text encodings (`encoding="utf-8"` or `utf-8-sig` when required) for file I/O.
- Keep machine-readable outputs deterministic and structured (for example status reports with `status` and `diagnostics` fields).
- Write focused tests with isolated temporary directories and explicit mocks for external effects.

## Documentation and collaboration

- Follow the shared [software quality standard](https://github.com/d2hydro/devtools/blob/main/standards/software-quality.md) maintained in `d2hydro/devtools`.
- Define functional requirements before designing technical solutions.
- Use `architect` for design, `implementer` for implementation and `reviewer` for independent review.
- Document significant architectural decisions.
- Write concise documentation in English.
- Use English for code, identifiers, comments and docstrings.
- Keep documentation consistent with actual software behavior.