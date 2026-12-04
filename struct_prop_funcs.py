import math
import pandas as pd

def check_material(material, material_df):
    if material not in material_df.columns:
        print(f"\nMaterial '{material}' not found.\n")

        matches = [
            c for c in material_df.columns
            if material.replace(" ", "") ==
               c.replace(" ", "")
        ]

        if matches:
            print("Did you mean:")
            for m in matches:
                print("   ", m)
        return False
    return True


def assign_materials_to_members(members, manual_assignments, material_df, default_material):
    """
    Assign material properties to members.

    Materials can be assigned manually to selected members.
    Any member not explicitly assigned receives the default material.

    Parameters
    ----------
    members : dict
        Dictionary of Member objects.

    manual_assignments : dict
        Dictionary of the form:
        {"Material Name": ["A-B", "B-C"],
         "Another Material": ["C-D"]}

    material_df : DataFrame
        Material properties keyed by material name.

    default_material : str
        Material assigned to all members that do not
        appear in manual_assignments.

    Returns
    -------
    DataFrame
        Table of member material assignments and
        associated properties.
    """

    # Create a lookup dictionary so that:
    #
    # "A-B" -> "Steel"
    # "B-C" -> "Timber"
    member_to_material = {}
    for material, member_list in manual_assignments.items():
        for member_name in member_list:
            if member_name in member_to_material:
                print(f"\nWarning: member '{member_name}' assigned multiple materials\n")
            member_to_material[member_name] = material

    # Assign materials to every member
    for m in members.values():
        # Use manually assigned material if present,
        # otherwise use the default material.
        material = member_to_material.get(m.label,default_material)
        m.material = material
        # Get material properties from the
        # imported materials table.
        if not check_material(material, material_df):
            continue
        props = material_df[material]
        # Copy each property into the member.
        for prop in props.keys():
            m.properties[prop] = props[prop]

    # Create a dataframe summarising member
    # material assignments and properties
    colnames = ("Member","Material","E","fc","ft","Density")
    df = pd.DataFrame(columns=colnames)

    for i, m in enumerate(members.values()):
        df._set_value(index=i,col="Member",value=m.label)
        df._set_value(index=i,col="Material",value=m.material)

        # Add all member properties to the table.
        props = m.properties
        for p in props:
            df._set_value(index=i,col=p,value=props[p])

    # Use member names as row labels.
    df.set_index("Member", inplace=True)
    
    return df

#   SUPPORT CONDITIONS
def apply_joint_conditions(nodes, joint_conditions):
    for n in nodes.values():
        n.condition = "Pinned"
    for condition, labels in joint_conditions.items():
        for label in labels:
            if label not in nodes:
                print(  f"Warning: node '{label}' not found "
                        f"when assigning {condition}"  )
                continue
            nodes[label].condition = condition


def clear_loads(nodes, members):
    for n in nodes.values():
        n.F_x = 0.0
        n.F_y = 0.0
    for m in members.values():
        m.udl_x = 0.0
        m.udl_y = 0.0

#   LOAD ASSIGNMENT
def calculate_total_forces(nodes, members):
    """
    Calculate total nodal loads.

    Member UDLs are converted into equivalent nodal
    loads and added to any point loads already applied
    directly to the nodes.

    Positive conventions:
        F_x : left to right
        F_y : downward
    """

    # Start with applied nodal loads
    for n in nodes.values():
        n.F_xtotal = n.F_x
        n.F_ytotal = n.F_y

    # Add equivalent loads from member UDLs
    for m in members.values():

        Fx_udl = m.udl_x
        Fy_udl = m.udl_y

        L = m.length

        # Equivalent nodal loads for a constant UDL
        Fx_eq = Fx_udl * L / 2
        Fy_eq = Fy_udl * L / 2

        m.start_node.F_xtotal += Fx_eq
        m.start_node.F_ytotal += Fy_eq

        m.end_node.F_xtotal += Fx_eq
        m.end_node.F_ytotal += Fy_eq
