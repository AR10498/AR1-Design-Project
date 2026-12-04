#!/usr/bin/env python
# coding: utf-8

# ### Exercise model answers

# In[ ]:


### PRINT THE TOTALS HERE ###

for n in nodes.values():
    print(n.label, n.F_xtotal, n.F_ytotal)


# In[ ]:


### Compute combined stresses (axial + bending) for all members.
### =======
### MODEL ANSWER
### ==========
import numpy as np 



max_stress,stresses = calculate_stresses(members)

viz.visualize_truss(nodes, members, textscale=0.9, show_reactions=True, plot_loads=True, show_node_labels=True, show_load_labels=True, show_stresses=True, show_colorbar=True )

