# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.abspath(Path('..')))
sys.path.insert(0, os.path.abspath(Path('..','..','src','strauss','presets')))
sys.path.insert(0, os.path.abspath('.'))

import strauss
from yamls_to_tables import write_style_tables, write_tables

# -- Project information -----------------------------------------------------

project = 'STRAUSS'
copyright = '2023, Dr. James Trayford'
author = 'Dr. James Trayford'

# The full version, including alpha/beta/rc tags
release = strauss.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc', 'sphinx.ext.doctest',
              'sphinx.ext.intersphinx', 'sphinx.ext.todo',
              'sphinx.ext.ifconfig', 'sphinx.ext.viewcode',
              'sphinx.ext.inheritance_diagram',
              'sphinx.ext.autosummary','sphinx.ext.coverage',
              'sphinx.ext.napoleon', "myst_parser",
              "sphinx_exec_code", 'sphinxcontrib.jquery']

html_js_files = [
    'js/custom.js',
    # GoatCounter (cookieless, no personal data): docs page views, recorded as /docs/<path>.
    ('https://gc.zgo.at/count.js',
     {'async': 'async', 'data-goatcounter': 'https://wmfw23.goatcounter.com/count'}),
]

# Colab redirect pages (docs/make_colab_redirects.py), served at <docs>/colab/<Notebook>.html
html_extra_path = ['_extra']

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'tables.md',
                    'builtin_styles.md', 'behaviour_options.md',
                    'style_tables.md']

todo_include_todos = True

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'
# html_theme_path = [sphinx_pdj_theme.get_html_theme_path()]

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

html_css_files = ['custom.css']

myst_footnote_transition = False

# html_theme_options = {
#     'page_width': '1200px'
# }

# -- Generated pages ---------------------------------------------------------

def generate_tables(app):
    write_tables(Path(app.srcdir, 'tables.md'))
    write_style_tables(Path(app.srcdir, 'builtin_styles.md'),
                       Path(app.srcdir, 'behaviour_options.md'),
                       Path(app.srcdir, 'style_tables.md'))

def setup(app):
    app.connect('builder-inited', generate_tables)
