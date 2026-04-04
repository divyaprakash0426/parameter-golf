DOT := dot
SRC_DIR := src
PDF_DIR := pdf
PNG_DIR := png
FIGURES := \
	byte_recursive_transformer_family \
	recursive_block_structure \
	cross_domain_synthesis_map

.PHONY: all render-pdf render-png clean

all: render-pdf render-png

render-pdf: $(FIGURES:%=$(PDF_DIR)/%.pdf)

render-png: $(FIGURES:%=$(PNG_DIR)/%.png)

$(PDF_DIR)/%.pdf: $(SRC_DIR)/%.dot | $(PDF_DIR)
	$(DOT) -Tpdf $< -o $@

$(PNG_DIR)/%.png: $(SRC_DIR)/%.dot | $(PNG_DIR)
	$(DOT) -Tpng -Gdpi=220 $< -o $@

$(PDF_DIR) $(PNG_DIR):
	mkdir -p $@

clean:
	rm -f $(PDF_DIR)/*.pdf $(PNG_DIR)/*.png
