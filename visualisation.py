import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm

def visualize_truss(
    nodes,
    members,
    ax=None,
    max_util=None,
    textscale=1.0,
    show_reactions=False,
    show_node_loads=False,
    show_member_loads=False,
    show_stresses=False,
    show_utilisations=False,
    show_bending_moments=False,
    show_forces=False,
    show_reaction_labels=True,
    show_node_labels=False,
    show_member_labels=False,
    show_force_labels=False,
    show_bending_moment_labels=False,
    show_stress_labels=False,
    show_material_labels=False,
    show_load_labels=False,
    show_colorbar=False,
    signed_stresses=False,
    moment_scale=0.5
):
    """
    Unified visualization for truss/frame structure.
    Can display stresses, utilisations, or both.
    - show_stresses=True → stress color map
    - show_utilisations=True → rainbow utilization overlay
    """

    # Node symbol mapping
    mapping = {
        "Pinned": ("o", "b", "none"),           # marker, edgecolor, facecolor
        "Fixed": ("s", "b", "none"),
        "Reaction_Fixed": ("s", "k", "k"),
        "Reaction_Pinned": ("o", "k", "k"),
        "Reaction_Roller_H": ("^", "k", "k"),
        "Reaction_Roller_V": (">", "k", "k")
    }

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.figure
    ax.set_aspect('equal')
    ax.grid(True)

    xs = [n.coords[0] for n in nodes.values()]
    ys = [n.coords[1] for n in nodes.values()]
    
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    
    arrow_len = 0.1 * span
    head_width = 0.25 * arrow_len
    head_length = 0.25 * arrow_len
    
    text_offset = 0.03 * span / max(len(nodes), 1)

    if show_stresses:
        stresses = {m.label: m.stress for m in members.values()}
        
        # Stress colormap setup 
        stress_cmap, stress_norm = None, None
        vmax = max(max(abs(s) for s in stresses.values()), 1e-6)
        
        vmin = -vmax
        stress_norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
        stress_cmap = mcolors.LinearSegmentedColormap.from_list(
            "stressmap", [(0.0, "darkred"), (0.5, "lightgrey"), (1.0, "darkblue")]
        )    

    if show_utilisations:
        utilisations = {m.label: m.utilisation for m in members.values()}

        # Utilisation colormap setup
        util_cmap, util_norm = None, None
        util_colors = {}
        if max_util==None:
            max_util = max(utilisations.values())
        util_cap = max(1.5, max_util)
        util_norm = mcolors.Normalize(vmin=0, vmax=util_cap)
        util_cmap = plt.get_cmap("rainbow")
        util_colors = {mname: util_cmap(util_norm(min(utilisations[mname], util_cap))) 
                       for mname in utilisations}

    # Draw members and labels
    for m in members.values():
        n1 = m.start_node
        n2 = m.end_node
        
        if n1.label > n2.label:
            n1, n2 = n2, n1
        
        x1, y1 = n1.coords[:2]
        x2, y2 = n2.coords[:2]

        # Axial force convention:
        #
        #   Positive  -> tension     -> blue
        #   Negative  -> compression -> red
        #
        # Force magnitudes are stored in:
        #     m.axial_force
        # Base color for member
        col = "grey"
        if show_forces and not show_stresses:
            F = m.axial_force
            if F > 1e-6: col="blue"
            elif F < -1e-6: col="red"
       
        # Stress coloring
        if show_stresses:
            sigma = stresses.get(m.label, 0.0)
            col = stress_cmap(stress_norm(sigma))

        # Utilisation overlay
        if show_utilisations and utilisations and m.label in util_colors:
            col = util_colors[m.label]


        # Draw straight member
        ax.plot([x1,x2],[y1,y2], color=col, lw=2)

        # Member labels 
        label = ""
        if show_member_labels: label += f"{m.label}"
        if show_material_labels and hasattr(m,"material") and m.material is not None:
            label += f"\n{m.material}"
        if show_force_labels:
            F_val = m.axial_force
            if abs(F_val) > 1e-6:
                label += f"\nF = {m.axial_force:.1f}"
        if show_bending_moment_labels:
            M_max = m.bending_moments.get('M_max', 0.0)
            M_min = m.bending_moments.get('M_min', 0.0)
            M_val = max(abs(M_max), abs(M_min))
            if abs(M_val) > 1e-6:            
                label += f"\nM = {M_val:.1f}"
        if show_stress_labels and stresses and m.label in stresses:
            sigma_val = stresses[m.label]
            if abs(sigma_val) > 1e-6:
                label += f"\nσ = {stresses[m.label]:.1f} MPa"
                
        if label:
            dx = x2 - x1
            dy = y2 - y1
            L = math.hypot(dx, dy)
        
            if L < 1e-9:
                continue
        
            # Text rotation
            rotation = np.degrees(np.arctan2(dy, dx))
        
            if rotation > 90:
                rotation -= 180
            elif rotation < -90:
                rotation += 180
        
            if abs(rotation) > 85:
                rotation = 90
        
            # Unit normal
            nx = -dy / L
            ny = dx / L
        
            # Mid-point
            label_x = x1 + dx*0.4
            label_y = y1 + dy*0.4
        
            offset = 3 * text_offset
        
            ax.text(
                label_x + nx * offset,
                label_y + ny * offset,
                label,
                rotation=rotation,
                rotation_mode="anchor",
                fontsize=9 * textscale,
                ha="center",
                va="center",
                color="purple"
            )
            
    # Draw bending moment curves separately 
    if show_bending_moments:
        for m in members.values():
            moments = m.bending_moments
            if 'points' not in moments:
                continue
            M_curve = np.array(moments['points'])
            if np.allclose(M_curve,0.0): continue

            x1, y1 = m.start_node.coords[:2]
            x2, y2 = m.end_node.coords[:2]
            dx = x2 - x1
            dy = y2 - y1            
            L = math.hypot(dx, dy)
            if L < 1e-9: continue
            nx = -dy / L
            ny = dx / L

            n_points = len(M_curve)
            xs_curve = np.linspace(x1,x2,n_points)
            ys_curve = np.linspace(y1,y2,n_points)

            sagging = -M_curve*moment_scale
            plot_xs = xs_curve - nx*sagging
            plot_ys = ys_curve - ny*sagging
            ax.plot(plot_xs, plot_ys, color="orange", lw=2, zorder=3)

    # Plot nodes 
    for n in nodes.values():
        marker, edge, face = mapping.get(n.condition,("o","b","none"))
        ax.plot(n.coords[0], n.coords[1], marker=marker, markeredgecolor=edge, markerfacecolor=face, markersize=8)
        if n.condition=='Reaction_Roller_H':
            ax.plot(n.coords[0]-head_width/3, n.coords[1]-head_width/1.5, marker='o', markeredgecolor=edge, markerfacecolor=face, markersize=3)
            ax.plot(n.coords[0]+head_width/3, n.coords[1]-head_width/1.5, marker='o', markeredgecolor=edge, markerfacecolor=face, markersize=3)
        if n.condition=='Reaction_Roller_V':
            ax.plot(n.coords[0]-head_width/1.5, n.coords[1]+head_width/3, marker='o', markeredgecolor=edge, markerfacecolor=face, markersize=3)
            ax.plot(n.coords[0]-head_width/1.5, n.coords[1]-head_width/3, marker='o', markeredgecolor=edge, markerfacecolor=face, markersize=3)
        if show_node_labels:
            ax.text(n.coords[0]+0.02, n.coords[1]+0.02, n.label,
                    fontsize=10*textscale, weight="bold")

    # Plot node loads
    if show_node_loads:
        for n in nodes.values():
            Fx = n.F_x
            Fy = n.F_y
    
            # Horizontal load
            # Positive Fx acts to the right
            if Fx > 0:
                ax.arrow(n.coords[0] - arrow_len, n.coords[1], arrow_len, 0, fc='m', ec='m', width=head_width/10, head_width=head_width, head_length=head_length, length_includes_head=True, zorder=1000)
                if show_load_labels:
                    ax.text(n.coords[0] - arrow_len - text_offset,n.coords[1] + text_offset,f"Fx={Fx:+.1f} kN",color='m',fontsize=8*textscale,ha='center')
            elif Fx < 0:
                ax.arrow(n.coords[0] + arrow_len,n.coords[1],-arrow_len,0,fc='m',ec='m',width=head_width/10,head_width=head_width,head_length=head_length,length_includes_head=True,zorder=1000)
                
                if show_load_labels:
                    ax.text(n.coords[0] + arrow_len + text_offset,n.coords[1] + text_offset,f"Fx={Fx:+.1f} kN",color='m',fontsize=8*textscale,ha='center')
    
            # Vertical load
            # Positive Fy acts downward
            if Fy > 0:
                ax.arrow(n.coords[0],n.coords[1] + arrow_len,0,-arrow_len,fc='m',ec='m',width=head_width/10,head_width=head_width,head_length=head_length,length_includes_head=True,zorder=1000)
                if show_load_labels:
                    ax.text(n.coords[0],n.coords[1] + arrow_len + text_offset,f"Fy={Fy:+.1f} kN",color='m',fontsize=8*textscale,ha='center')
            elif Fy < 0:
                ax.arrow(n.coords[0],n.coords[1] - arrow_len,0,arrow_len,fc='m',ec='m',width=head_width/10,head_width=head_width,head_length=head_length,length_includes_head=True,zorder=1000)
    
                if show_load_labels:
                    ax.text(n.coords[0],n.coords[1] - arrow_len - text_offset,f"Fy={Fy:+.1f} kN",color='m',fontsize=8*textscale,ha='center')

    # Plot Member UDLs (Global Orientation) 
    if show_member_loads:
        for m in members.values():  
            Fx_udl = m.udl_x 
            Fy_udl = m.udl_y
    
            if abs(Fx_udl) < 1e-6 and abs(Fy_udl) < 1e-6:
                continue
    
            # Member geometry
            x1, y1 = m.start_node.coords[:2]
            x2, y2 = m.end_node.coords[:2]
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1e-9:
                continue
    
            # Positive UDL directions:
            #   +udl_x → right
            #   +udl_y → down
            qx, qy = Fx_udl, -Fy_udl  
            qmag = math.hypot(qx, qy)
            if qmag == 0:
                continue
            qx, qy = qx / qmag, qy / qmag
    
            # Arrow parameters
            offset = 0.15 * arrow_len
            tail_length = 0.4 * arrow_len
            n_arrows = max(5, int(L / (0.3 * span)))
            tail_points = []
    
            for i in range(n_arrows + 1):
                frac = i / n_arrows
                px = x1 + frac * (x2 - x1)
                py = y1 + frac * (y2 - y1)
    
                # Offset in global direction
                tail_x = px - qx * (offset + tail_length)
                tail_y = py - qy * (offset + tail_length)
    
                ax.arrow(
                    tail_x,
                    tail_y,
                    qx * tail_length,
                    qy * tail_length,
                    fc='orange',
                    ec='orange',
                    width=head_width/10,
                    head_width=head_width * 0.5,
                    head_length=head_length * 0.5,
                    length_includes_head=True,
                    zorder=2
                )
    
                tail_points.append((tail_x, tail_y))
    
            # Connect all arrow tails with a line
            tail_xs, tail_ys = zip(*tail_points)
            ax.plot(tail_xs, tail_ys, color='orange', lw=1, zorder=1)
    
            # Place label at the end of the center arrow tail 
            mid_i = len(tail_points) // 2
            tail_x, tail_y = tail_points[mid_i]
    
            # Move label opposite to load direction (outside tail)
            label_offset = max(text_offset * arrow_len, 0.1)
            label_x = tail_x - qx * label_offset
            label_y = tail_y - qy * label_offset
    
            ax.text(
                label_x, label_y,
                f"{qmag:.1f} kN/m",
                color='orange',
                fontsize=8 * textscale,
                weight='bold',
                ha='center',
                va='center'
            )

    # Plot reactions 
    if show_reactions:
        for n in nodes.values():
            Rx, Ry = n.R_x, n.R_y
            # Horizontal reaction arrow
            if Rx > 1e-9:
                ax.arrow(n.coords[0]-arrow_len, n.coords[1], arrow_len, 0,
                         fc='black', ec='black', width=head_width/10, head_width=head_width, head_length=head_length, length_includes_head=True, zorder=1000)
                if show_reaction_labels:
                    ax.text(n.coords[0]-arrow_len-text_offset, n.coords[1]+text_offset, f"Rx={Rx:.1f} kN", color='black', fontsize=8*textscale, ha='center')
            elif Rx < -1e-9:
                ax.arrow(n.coords[0]+arrow_len, n.coords[1], -arrow_len, 0,
                         fc='black', ec='black', width=head_width/10, head_width=head_width, head_length=head_length, length_includes_head=True, zorder=1000)
                if show_reaction_labels:
                    ax.text(n.coords[0]+arrow_len+text_offset, n.coords[1]+text_offset, f"Rx={Rx:.1f} kN", color='black', fontsize=8*textscale, ha='center')
                
            # Vertical reaction arrow: always drawn below node
            vert_offset = arrow_len
            if Ry > 1e-9:
                ax.arrow(n.coords[0], n.coords[1]+vert_offset,0,-vert_offset, fc='black', ec='black',
                         width=head_width/10, head_width=head_width, head_length=head_length, length_includes_head=True, zorder=1000)
                if show_reaction_labels:
                    ax.text(n.coords[0], n.coords[1]+vert_offset+text_offset,
                            f"Ry={Ry:.1f} kN", color='black', fontsize=8*textscale, ha='center', va='top')
            elif Ry < -1e-9:
                ax.arrow(n.coords[0], n.coords[1]-vert_offset, 0, vert_offset, fc='black', ec='black',
                         width=head_width/10, head_width=head_width, head_length=head_length, length_includes_head=True, zorder=1000)
                if show_reaction_labels:
                    ax.text(n.coords[0], n.coords[1]-vert_offset-text_offset,
                            f"Ry={Ry:.1f} kN", color='black', fontsize=8*textscale, ha='center', va='top')

    

    # Colorbars 
    if show_colorbar:
        if show_stresses and stress_cmap:
            sm = cm.ScalarMappable(norm=stress_norm, cmap=stress_cmap)
            cbar = plt.colorbar(sm, ax=ax, orientation="vertical", shrink=0.8)
            cbar.set_label("Member Stress (MPa)\nBlue=Tension, Red=Compression", fontsize=9 * textscale)

        if show_utilisations and util_cmap:
            sm2 = cm.ScalarMappable(norm=util_norm, cmap=util_cmap)
            cbar2 = plt.colorbar(sm2, ax=ax, orientation="vertical", shrink=0.8)
            cbar2.set_label("Utilisation ratio (σ / allowable)", fontsize=9 * textscale)

    ax.set_title("Truss Visualization", fontsize=11 * textscale)
    if ax==None:
        plt.show()
    return fig, ax