"""Sphinx configuration for the colocx documentation site."""

import colocx

project = "colocx"
author = "Wenxin Jiang, Jian Yin, Yi Yang, Mingxuan Cai"
copyright = f"2026, {author}"
version = release = colocx.__version__

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.mathjax"]
myst_enable_extensions = ["dollarmath"]
autodoc_member_order = "bysource"
add_module_names = False
napoleon_google_docstring = False
exclude_patterns = ["_build"]

html_theme = "furo"
html_title = f"colocx {release}"
html_theme_options = {
    "source_repository": "https://github.com/LucaJiang/colocx/",
    "source_branch": "master",
    "source_directory": "docs/",
}
