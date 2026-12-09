# Repository Guidelines

## Project Structure & Module Organization

This checkout is currently empty: no source, tests, assets, or project metadata are present yet. As the project takes shape, keep production code in clearly named top-level directories (for example, `src/`), tests in `tests/` or alongside the code they cover, and static files in `assets/`. Add a `README.md` describing the application and its layout when those conventions are established.

## Build, Test, and Development Commands

No build system or development commands are configured in this checkout. Before adding a toolchain, document its prerequisites and the exact commands for local development, building, and testing here and in `README.md`. Prefer reproducible commands that work from the repository root, such as `npm test` or `make build`, when appropriate to the chosen stack.

## Coding Style & Naming Conventions

No language-specific formatter or linter is configured. Follow the conventions of the selected language and adopt a formatter and linter alongside the initial implementation. Use descriptive, consistent names: `PascalCase` for types where the language convention calls for it, `camelCase` for variables and functions, and lowercase, hyphen-separated names for general directories and documentation files. Keep modules focused and avoid committing generated output unless the project requires it.

## Testing Guidelines

There are no tests or test framework in the current checkout. Add tests with the first meaningful implementation, colocate or group them consistently, and use filenames that clearly identify the code under test (for example, `feature.test.ts`). Document the test command and any required services or fixtures. Run relevant tests before submitting changes.

## Commit & Pull Request Guidelines

Git history is unavailable in this checkout, so no established commit convention can be inferred. Use short, imperative commit subjects (for example, `Add candidate search endpoint`) and keep each commit focused. Pull requests should explain the change and its motivation, list validation performed, link related issues when applicable, and include screenshots for user interface changes.

## Security & Configuration

Do not commit credentials, tokens, or local environment files. Provide safe example configuration with placeholders, and document required environment variables without exposing secret values.
