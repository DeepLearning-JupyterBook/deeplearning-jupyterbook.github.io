# Welcome

This is a hands-on introduction to **deep learning**. It starts with the smallest ingredients of a neural
network and builds step by step towards modern architectures and applications. Every concept comes with
code that you can run, change and break.

The book was developed for the deep learning course of the
[Brain and Behaviour Master's programme](https://www.uni-giessen.de/de/studium/studienangebot/master/mbb?set_language=de)
at [Justus-Liebig University of Giessen](https://www.uni-giessen.de/jlyou/en/index.html). Some examples
are therefore chosen with *Experimental Psychologists* and *Cognitive Neuroscientists* in mind, but the
material is for **anyone who wants to learn deep learning**.

## What you will learn

* to understand **every layer** of a neural network, like the bricks of a Lego set, from convolutions to
  attention;
* to build, train and evaluate your own models in **PyTorch**;
* to apply them to images, sounds, text and generative tasks;
* to **look inside** trained networks and study them with controlled experiments;
* to use deep networks as **tools and models in the study of the brain and behaviour**, and to be careful
  about what such comparisons can and cannot tell us.

## Is this book for you?

You need **basic Python** (variables, loops, functions, classes). If you are new to Python, start with the
[Python course](notebooks/python_course/beginners.ipynb) at the end of the book. A little **linear
algebra** (vectors and matrices) and a rough idea of what a derivative is will help. No previous deep
learning experience and no powerful computer are required to get started.

## Where to start

1. **[Set up your environment](markdowns/environment_setup.md)**, or run the notebooks in your browser
   with Google Colab.
2. **[Network's Building Blocks](notebooks/networks_building_blocks.ipynb)**: understand the bricks.
3. **[Quick Start: Shape Detective](notebooks/quick_start.ipynb)**: draw your own dataset, train a
   network, and find out whether it really learned what you think it did.

If you prefer to see a complete project first, start with the Quick Start and look up the bricks as you go.

## The map of the book

| Part | What is inside |
|---|---|
| **Prerequisites** | setting up your environment |
| **Foundations** | [building blocks](notebooks/networks_building_blocks.ipynb), [quick start](notebooks/quick_start.ipynb), [how learning works](notebooks/optimisation_learning.ipynb) |
| **Applications** | [vision](notebooks/vision.ipynb), [sound, text and multiple modalities](notebooks/other_modalities.ipynb), [generative models](notebooks/generative_models.ipynb) |
| **Looking inside** | [interpretation techniques](notebooks/interpretation_techniques.ipynb), including activations, lesioning, linear probes and representational similarity analysis |
| **Beyond** | [working on bigger projects](notebooks/big_projects.ipynb), [reinforcement learning](notebooks/reinforcement_learning.ipynb) |
| **Practice** | assignments, student projects and the Python course |

```{admonition} A book in progress
:class: note
The book grows over time. **Recently updated:** the environment setup, the building blocks (with new pages
on residual connections, embeddings, attention and combining the blocks), the quick start, and the
chapter on optimisation and learning (gradients, learning rates, optimisers, initialisation and overfitting).
**Planned:** a chapter on recurrent neural networks, and a fuller treatment of reinforcement learning.
```

```{admonition} Play with notebooks!
The best way to master the material is through hands-on practice! You can open the notebooks in Google
Colab by clicking the <i class="fas fa-rocket"></i> icon at the top of the page. You can also access all
materials in our
[GitHub repository <i class="fab fa-github"></i>](https://github.com/DeepLearning-JupyterBook/deeplearning-jupyterbook.github.io),
which you can clone to run them on your own computer.
```

```{admonition} A good way to study a notebook
:class: tip
The tutorial notebooks share one structure: the goals (**By the end of this notebook you can**) at the
top, then **Test yourself** and a **Summary** at the end.

1. **Predict** what a cell will do before you run it.
2. **Run** it, and explain any difference from your prediction.
3. **Change** one thing and repeat.
4. Answer the **questions and exercises** before opening the solutions.
```

```{admonition} Please give feedback!
:class: tip
If you come across any issues, bugs, typos, confusing explanations or figures that could be better,
please let us know! You can report them through the <i class="fab fa-github"></i>
[issue tracker](https://github.com/DeepLearning-JupyterBook/deeplearning-jupyterbook.github.io/issues)
or simply click the <i class="fab fa-github"></i> icon at the top of any page and select
“open issue”. We also welcome requests for new materials, and if you’d like to contribute,
pull requests <i class="fa-regular fa-face-smile"></i> are highly appreciated.
```

## Table of contents
```{tableofcontents}
```

## External materials

Below is a list of materials that can complement the course content.

### Python tutorials

While the tutorials explain Python code in great detail, familiarity with Python is required to
follow the course. Useful materials for inexperienced Python programmers:
1. [The Python Tutorial](https://docs.python.org/3/tutorial/)
2. [W3Schools Python Tutorial](https://www.w3schools.com/python/)
3. [Python Numpy Tutorial](https://cs231n.github.io/python-numpy-tutorial/)

### Recommended resources
There are several online resources covering theoretical and practical aspects of deep learning:
1. [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)
2. [Dive into Deep Learning](https://d2l.ai/index.html)
3. [UvA Deep Learning Tutorials](https://uvadlc-notebooks.readthedocs.io/en/latest/)
4. [Understanding Deep Learning](https://udlbook.github.io/udlbook/)
