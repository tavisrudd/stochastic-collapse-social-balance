SHELL := /bin/bash
export SOURCE_DATE_EPOCH := 1797552000
.PHONY: check update
check update:
	@set -eu; out=$$(mktemp -d); trap 'rm -rf "$$out"' EXIT; \
	latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir="$$out" main.tex; \
	if grep -Em 4 'Overfull|Missing character|LaTeX Warning|undefined references' "$$out/main.log" | head -4 | grep -q .; then exit 1; fi; \
	if [[ "$@" == update ]]; then cp "$$out/main.pdf" .; fi; \
	cmp main.pdf "$$out/main.pdf"
