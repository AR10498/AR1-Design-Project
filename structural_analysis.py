import math
import numpy as np
import itertools


#   STRUCTURAL ANALYSIS - Reactions
def reset_reactions_and_loads(nodes):
    """
    Clear only the stored reaction data on nodes.
    Does NOT touch applied loads (Fx, Fy, Fx_total, Fy_total, etc.)
    """
    for n in nodes.values():
        n.R_x = 0.0
        n.R_y = 0.0

def compute_support_reactions(nodes, verbose=True):
    """
    Compute 2D support reactions satisfying ΣFx=0, ΣFy=0, ΣM=0.
    Solves moment equilibrium first.
    Uses moment convention: M = x*Fy - y*Fx
    Respects support types:
        Reaction_Fixed    -> Rx & Ry
        Reaction_Pinned   -> Rx & Ry
        Reaction_Roller_H -> Ry only
        Reaction_Roller_V -> Rx only
    """
    # Reset previous reactions and total loads 
    reset_reactions_and_loads(nodes)
    
    # Step 1: Identify supports 
    supports = {label: n for label, n in nodes.items()
                if n.condition.startswith("Reaction")}
    reactions = {label: {"R_x": 0.0, "R_y": 0.0} for label in supports}

    if len(supports) < 1:
        print("! No supports found. Returning zeros.")
        return reactions

    # Step 2: Restrained directions 
    def restrained(cond):
        if cond == "Reaction_Fixed":      return True, True
        if cond == "Reaction_Pinned":     return True, True
        if cond == "Reaction_Roller_H":   return False, True
        if cond == "Reaction_Roller_V":   return True, False
        return False, False  # internal joints

    # Step 3: Sum applied forces -- looks for n.F_xtotal else takes n.f_x
    total_Fx = sum((n.F_xtotal or n.F_x) for n in nodes.values())
    total_Fy = sum((n.F_ytotal or n.F_y) for n in nodes.values())

    # Step 4: Reference point for moments 
    labels = list(supports.keys())
    ref_label = labels[0]
    x_ref, y_ref = supports[ref_label].coords[:2]

    # Step 5: Total applied moment (xFy - yFx) 
    M_loads = 0.0
    for n in nodes.values():
        Fx = n.F_xtotal
        Fy = n.F_ytotal
        x, y = n.coords[:2]
        dx, dy = x - x_ref, y - y_ref
        Mz = dx * Fy - dy * Fx
        M_loads += Mz

    # Step 6: Build unknowns only for restrained directions 
    unknowns = []
    label_to_vars = {}
    for label, s in supports.items():
        Rx_rest, Ry_rest = restrained(s.condition)
        label_to_vars[label] = {"R_x": None, "R_y": None}
        if Rx_rest:
            label_to_vars[label]["R_x"] = len(unknowns)
            unknowns.append(f"{label}_Rx")
        if Ry_rest:
            label_to_vars[label]["R_y"] = len(unknowns)
            unknowns.append(f"{label}_Ry")

    n_unknowns = len(unknowns)
    if n_unknowns == 0:
        print("! No restrained directions. Returning zeros.")
        return reactions

    # Step 7: Assemble equilibrium equations 
    A = np.zeros((3, n_unknowns))
    b = np.zeros(3)

    # ΣFx = 0
    for label, vars in label_to_vars.items():
        if vars["R_x"] is not None:
            A[0, vars["R_x"]] = 1.0
    b[0] = total_Fx

    # ΣFy = 0
    for label, vars in label_to_vars.items():
        if vars["R_y"] is not None:
            A[1, vars["R_y"]] = 1.0
    b[1] = total_Fy

    # ΣM = 0 about reference
    for label, vars in label_to_vars.items():
        x, y = supports[label].coords[:2]
        dx, dy = x - x_ref, y - y_ref
        if vars["R_x"] is not None:
            A[2, vars["R_x"]] = dy
        if vars["R_y"] is not None:
            A[2, vars["R_y"]] = dx
    b[2] = M_loads

    # Step 8: Solve 
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    for i, name in enumerate(unknowns):
        label, comp = name.split("_")
        comp = f"R_{comp[-1]}"
        reactions[label][comp] = -sol[i]

    # Step 9: Equilibrium check 
    Fx_check = total_Fx + sum(r["R_x"] for r in reactions.values())
    Fy_check = total_Fy + sum(r["R_y"] for r in reactions.values())
    M_check = M_loads + sum(
        (supports[l].coords[0] - x_ref) * r["R_y"] -
        (supports[l].coords[1] - y_ref) * r["R_x"]
        for l, r in reactions.items()
    )

    if verbose:
        print("\nSupport Reactions")
        print("-----------------")
        for label, r in reactions.items():
            print(f"{label}: Rx={r['R_x']:+.3f}, Ry={r['R_y']:+.3f}")
        print("\nEquilibrium Check")
        print("-----------------")
        print(f"ΣFx = {Fx_check:+.3f}")
        print(f"ΣFy = {Fy_check:+.3f}")
        print(f"ΣM  = {M_check:+.3f} (about {ref_label})")

    for label,comp in reactions.items():
        nodes[label].R_x = comp['R_x']
        nodes[label].R_y = comp['R_y']

    return reactions




# ======================
# STRUCTURAL ANALYSIS - Calculate Axial Forces
# ======================
def solve_truss_joint_iteration(nodes, members, tol_length=1e-12, max_iter=100):
    """
    Solve truss member forces using joint iteration method.
    Accounts for:
      - Point loads at nodes (Fx, Fy)
      - Equivalent nodal loads from member UDLs (Fx_total, Fy_total)
      - Support reactions
    Returns dict: {member_name: force_value}
    """
    member_forces = {mname: None for mname in members}

    # Map node labels to connected members
    node_connections = {n.label: [] for n in nodes.values()}
    for m in members.values():
        node_connections[m.start_node.label].append(m)
        node_connections[m.end_node.label].append(m)

    # Total forces at nodes = point loads + UDLs + reactions
    node_forces = {}
    for n in nodes.values():
        Fx = n.F_xtotal + n.R_x
        Fy = n.F_ytotal + n.R_y
        node_forces[n.label] = np.array([Fx, Fy])

    for iteration in range(max_iter):
        progress = False
        for n_label, connected_members in node_connections.items():
            node = next(nd for nd in nodes.values() if nd.label == n_label)
            unknowns = [m for m in connected_members if member_forces[m.label] is None]
            if not unknowns:
                continue
            if len(unknowns) > 2:
                continue  # skip complex nodes for now

            # Helper: unit direction vector from node along member
            def dir_cos(m):
                other = m.end_node if m.start_node.label == n_label else m.start_node
                dx = other.coords[0] - node.coords[0]
                dy = other.coords[1] - node.coords[1]
                L = math.hypot(dx, dy)
                if L < tol_length:
                    return None
                return dx / L, dy / L

            # --- One unknown member ---
            if len(unknowns) == 1:
                m = unknowns[0]
                d = dir_cos(m)
                if not d:
                    continue
                dx, dy = d
                sum_fx = sum_fy = 0.0
                for km in connected_members:
                    Fk = member_forces[km.label]
                    if Fk is None:
                        continue
                    dkm = dir_cos(km)
                    if not dkm:
                        continue
                    sum_fx += Fk * dkm[0]
                    sum_fy += Fk * dkm[1]

                # Solve along member direction
                if abs(dx) > tol_length:
                    F = (node_forces[n_label][0] - sum_fx) / dx
                else:
                    F = (node_forces[n_label][1] - sum_fy) / dy
                member_forces[m.label] = F
                progress = True

            # --- Two unknown members ---
            elif len(unknowns) == 2:
                m1, m2 = unknowns
                d1 = dir_cos(m1)
                d2 = dir_cos(m2)
                if not d1 or not d2:
                    continue
                dx1, dy1 = d1
                dx2, dy2 = d2
                A = np.array([[dx1, dx2],
                              [dy1, dy2]])
                sum_fx = sum_fy = 0.0
                for km in connected_members:
                    Fk = member_forces[km.label]
                    if Fk is None:
                        continue
                    dkm = dir_cos(km)
                    sum_fx += Fk * dkm[0]
                    sum_fy += Fk * dkm[1]

                b = node_forces[n_label] - np.array([sum_fx, sum_fy])
                if abs(np.linalg.det(A)) < tol_length:
                    continue  # skip singular cases
                F1, F2 = np.linalg.solve(A, b)
                member_forces[m1.label] = F1
                member_forces[m2.label] = F2

                progress = True

        if not progress:
            break

    for mname,mforce in member_forces.items():
        members[mname].axial_force = mforce
    
    return member_forces

# ======================
# STRUCTURAL ANALYSIS - Calculate Bending Moment
# ======================
def compute_member_bending_moments(members):
    """
    Compute bending moments along members using UDLs and node conditions.
    - members: list of Member objects

    Returns dict {member_name: {'M_start', 'M_end', 'M_max', 'M_min', 'points'}}
    Sagging is positive and plotted perpendicular to the load direction.
    """
    moments = {}
    lengths = {name:member.length for name, member in members.items()}
    
    for m in members.values():
        L = lengths[m.label]
        Fx_udl = m.udl_x
        Fy_udl = m.udl_y
        dx = m.end_node.coords[0] - m.start_node.coords[0]
        dy = m.end_node.coords[1] - m.start_node.coords[1]
        L = m.length
        tx = dx / L
        ty = dy / L
        
        # unit normal
        nx = -ty
        ny = tx
        
        q_normal = Fx_udl * nx - Fy_udl * ny

        # Determine end moments based on node condition
        if "Fixed" in m.start_node.condition:
            M_start = q_normal * L**2 / 12
        else:
            M_start = 0.0
        
        if "Fixed" in m.end_node.condition:
            M_end = q_normal * L**2 / 12
        else:
            M_end = 0.0

        # Maximum moment at midspan for simply supported member with UDL
        mid_M = q_normal * L**2 / 8

        # Store min/max moments
        M_values = [M_start, M_end, mid_M]
        M_max = max(M_values)
        M_min = min(M_values)

        # Smooth quadratic moment curve along member
        n_points = 20
        xs_frac = np.linspace(0, 1, n_points)
        M_curve = []
        for frac in xs_frac:
            # Linear interpolation of end moments
            Mx = M_start * (1 - frac) + M_end * frac
        
            # Parabolic moment from transverse UDL
            Mx += q_normal * L**2 * frac * (1 - frac) / 2
        
            M_curve.append(Mx)

        momentvalues = {
            'M_start': M_start,
            'M_end': M_end,
            'M_max': M_max,
            'M_min': M_min,
            'points': M_curve,
            'Fx_udl': Fx_udl,
            'Fy_udl': Fy_udl
        }
        moments[m.label] = momentvalues
        m.bending_moments = momentvalues
        

    return moments


def check_determinacy(nodes, members):
    n_nodes = len(nodes)
    n_members = len(members)
    n_reactions = sum(n.unknowns for n in nodes.values())
    determinacy = 2 * n_nodes - (n_members + n_reactions)
    
    print("\nTruss Diagnostics")
    print("="*30)
    print(f"Number of nodes (joints):    {n_nodes}")
    print(f"Number of members:           {n_members}")
    print(f"Number of unknown reactions: {n_reactions}")
    print(f"Determinancy (2j - (m+r)):    {determinacy}")
    print("-"*30)
    
    print()
    if determinacy == 0:
        status = "=> Statically determinate (truss)"
    elif determinacy > 0:
        status = "!!! Unstable mechanism possible (truss)"
    else:
        status = "!!! Statically indeterminate (truss)"
    print(f"Status: {status}\n")
    
    print("Supports and unknown reaction components:")
    problem_supports = []
    for label, n in nodes.items():
        cond = n.condition
        if n.unknowns > 0:
            print(f" * Node {label}: {cond:20} -> {n.unknowns} unknown reaction(s)")
            if n.unknowns > 2:
                problem_supports.append((label, cond, "Too many unknown reactions → may cause indeterminacy"))
    
    if problem_supports:
        print("\nProblematic Supports:")
        for label, cond, issue in problem_supports:
            print(f"  Node {label:>3}: {cond:20} -> {issue}")
    else:
        print("\nNo problematic supports detected.")
    
    print("\nTotal unknown reaction check:")
    if n_reactions > 3:
        print(f"!!! Total unknown reactions = {n_reactions} > 3 --> system is statically indeterminate for rigid 2D body")
    elif n_reactions < 3:
        print(f"!!! Total unknown reactions = {n_reactions} < 3 --> system may be unstable (mechanism possible)")
    else:
        print(f"=> Total unknown reactions = {n_reactions} --> externally determinate")
    
    potential_mech_nodes = []
    for label, n in nodes.items():
        if n.unknowns == 0 and len(n.connectivity) < 2:
            print(f"Warning: Node {label} has {len(n.connectivity)} connected member(s)")
        cond = n.condition
        if n.unknowns > 0:
            continue  
        n_conn = len(n.connectivity) 
        if n_conn < 2:
            potential_mech_nodes.append((label, n_conn, "Too few connected members --> possible local mechanism"))
    
    if potential_mech_nodes:
        print("\nPotential Mechanism Nodes:")
        for label, n_conn, issue in potential_mech_nodes:
            print(f"  Node {label}: {n_conn} member(s) connected -> {issue}")
    else:
        print("\nNo obvious local mechanism nodes detected.")


def calculate_stresses(members, verbose=False):
    """
    Calculate combined member stresses.

    Stress is calculated from:
        - Axial force
        - Bending moment

    Returns
    -------
    max_stress : float
        Largest absolute stress in the structure.

    stresses : dict
        Dictionary of stresses keyed by member label.
    """

    stresses = {}

    max_stress = 0.0

    if verbose:
        print("\nMember Stresses")
        print("-------------")

    # Loop through all members
    for m in members.values():

        # Read section properties
        props = m.properties

        A = props['A']
        I = props['I_xx']
        y = props['y_xx']

        # Calculate axial stress
        F = m.axial_force

        # Convert force and area to MPa
        sigma_axial = (1e3 * F) / (A * 1e2)

        # Calculate bending stress
        moments = m.bending_moments

        M_max = moments["M_max"]
        M_min = moments["M_min"]

        # Use the largest bending moment
        M_max_abs = max(abs(M_max), abs(M_min))

        sigma_bending_max_abs = (
            (M_max_abs * 1e6) * y
            / (I * 1e4)
        )

        # Combine stresses
        # One side of the section
        sigma_total_pos = (sigma_axial + sigma_bending_max_abs)
        # Opposite side of the section
        sigma_total_neg = (sigma_axial - sigma_bending_max_abs)
        # Keep the most critical value
        if abs(sigma_total_pos)>= abs(sigma_total_neg):
            sigma_total = sigma_total_pos
        else:
            sigma_total = sigma_total_neg

        # Store member stress
        m.stress = sigma_total

        stresses[m.label] = sigma_total

        if verbose:
            print(m.label, sigma_total)

        # Update maximum stress found
        max_stress = max(max_stress, abs(sigma_total))

    return max_stress, stresses

def compute_utilisations(members, verbose=True):
    warn_limit=1.0
    utilisations = {}
    max_utilisation = 0.0
    overstressed = []

    if verbose:
        print("\nUtilisation Summary")
        print("="*75)
        print(f"{'Member':<10} {'σ_total (MPa)':>15} {'Allow (MPa)':>15} {'Type':>12} {'Utilisation':>15}")
        print("-"*75)
        print("-" * 75)

    
    for m in members.values():
        sigma = m.stress
        props = m.properties
    
        ft = props["ft"] 
        fc = props["fc"] 
    
        # Decide allowable stress based on sign
        # Positive stress = tension
        # Negative stress = compression
        if sigma >= 0:
            allowable = ft 
            stress_type = "Tension"
        else:
            allowable = fc 
            stress_type = "Compression"

        if allowable <= 0:
            util = float("inf")
        else:
            util = abs(sigma) / allowable
    
        utilisations[m.label] = util
        m.utilisation=util
        if not math.isinf(util):
            max_utilisation = max(max_utilisation, util)
    
        # Highlight overstressed members
        over = util - warn_limit
        allow_str = f"{allowable:.3f}" 
        util_str = f"{util:.3f}" 
    
        line = f"{m.label:<10} {sigma:15.3f} {allow_str:>15} {stress_type:>12} {util_str:>15}"
        if over > 0:
            line = line + " ***"
            overstressed.append((m.label, util))
        print(line)

    if verbose:        
        print(f"Max utilisation = {max_utilisation:.3f}")
        if overstressed:
            print(f"\n!!! Overstressed members (util > {warn_limit}):")
            for name, util in overstressed:
                print(f"  - {name}: {util}")
        else:
            print("\n=> All members within allowable limits.")
    return max_utilisation, utilisations



def compute_node_angles(nodes, members):
    """
    Calculate the angle between connected members at each node.

    Returns
    -------
    dict
        Dictionary keyed by node label. Each entry contains
        a list of tuples:

        (
            member_1_label,
            member_2_label,
            angle_degrees
        )
    """
    node_angles = {}
    # Loop through all nodes
    for n in nodes.values():
        # Find members connected to this node
        connected = [m for m in members.values()
                     if n in (m.start_node, m.end_node)]

        # Need at least two connected members
        # before an angle can be calculated
        if len(connected) < 2:
            continue

        node_angles[n.label] = []
        # Check every unique pair of members
        for m1, m2 in itertools.combinations(connected, 2):
            # Direction cosines already provide
            # a unit vector along each member
            cx1, cy1 = m1.direction_cosines
            cx2, cy2 = m2.direction_cosines

            # Reverse the vector if the member
            # ends at the current node so that
            # both vectors point away from the node
            if n is m1.end_node:
                cx1, cy1 = -cx1, -cy1

            if n is m2.end_node:
                cx2, cy2 = -cx2, -cy2

            # Dot product of the two unit vectors
            dot = cx1 * cx2 + cy1 * cy2

            # Avoid small rounding errors causing
            # values slightly outside [-1, 1]
            dot = max(min(dot, 1.0), -1.0)

            # Calculate included angle in degrees
            angle = math.degrees(math.acos(dot))

            # Store result
            node_angles[n.label].append((m1.label,m2.label,angle))

    return node_angles