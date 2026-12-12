"""First-order MG group matchers."""

from rdkit import Chem

from groupy import matching


def has_non_aromatic_neighbor(atom):
    """判断原子周围是否有非芳香原子"""
    flag = False
    neighbors = atom.GetNeighbors()
    for i in neighbors:
        if not i.GetIsAromatic():
            flag = True
            break
    return flag


def find_ring_atoms(mol, atom_idxs):
    """找出给定的原子索引元组中在环上的原子索引，并返回一个元组"""
    return list((i for i in atom_idxs if mol.GetAtomWithIdx(i).IsInRing()))


def is_in_same_ring(mol, atom_idxs: tuple):
    """判断一个元组中的原子索引是否在同一个环上"""
    flag = False
    all_rings = [list(i) for i in Chem.GetSymmSSSR(mol)]
    # set(i).issubset(j)
    for i in all_rings:
        if set(atom_idxs).issubset(i):
            flag = True
            break
    return flag


# An H count alone cannot distinguish saturated C from a carbonyl or vinyl
# carbon. Use X4 on alkyl linkers and X3 for non-cumulated alkene carbons.
def f_001(mol):
    """CH3"""
    query = matching.query('[C;H3;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_002(mol):
    """CH2"""
    query = matching.query('[C;H2;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_003(mol):
    """CH"""
    query = matching.query('[C;H1;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_004(mol):
    """C"""
    query = matching.query('[C;H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_005(mol):
    """CH2=CH"""
    query = matching.query('[C;H2;!R]=[C;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_006(mol):
    """CH=CH"""
    query = matching.query('[C;H;!R]=[C;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_007(mol):
    """CH2=C"""
    query = matching.query('[C;H2;!R]=[C;H0;X3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_008(mol):
    """CH=C"""
    query = matching.query('[C;H1;!R]=[C;H0;X3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_009(mol):
    """C=C"""
    query = matching.query('[C;H0;X3;!R]=[C;H0;X3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_010(mol):
    """CH2=C=CH"""
    query = matching.query('[C;H2;!R]=[C;H0;!R;D2]=[C;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_011(mol):
    """CH2=C=C"""
    query = matching.query('[C;H2;!R]=[C;H0;!R;D2]=[C;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_012(mol):
    """C=C=C
    2001年的论文12号基团是CH=C=CH,对应的SMART为[C;H1;!R;D2]=[C;H0;!R;D2]=[C;H1;!R;D2]
    """
    query = matching.query('[C;H0;!R]=[C;H0;!R;D2]=[C;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_013(mol):
    """CH#C"""
    query = matching.query('[C;H1;!R;D1]#[C;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_014(mol):
    """C#C"""
    query = matching.query('[C;H0;!R;D2]#[C;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_015(mol):
    """aCH"""
    query = matching.query('[c;H1;R1;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_016(mol):  # 麻烦且慢，但是应该可靠
    """aC fused with aromatic ring"""
    query = matching.query('[c;H0;R&!R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    real_match_list = []
    for i in match_list:
        atom_i = mol.GetAtomWithIdx(i[0])
        if not has_non_aromatic_neighbor(atom_i):  # 判断该原子是否有链接非芳香原子是为了防止把芳环上连接非芳香环也算进去
            real_match_list.append(i)
    return len(real_match_list), tuple(real_match_list)


def f_017(mol):  # 麻烦且慢，但是应该可靠
    """aC fused with nonaromatic subring"""
    query = matching.query('[c;H0;R&!R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    real_match_list = []
    for i in match_list:
        atom_i = mol.GetAtomWithIdx(i[0])
        if has_non_aromatic_neighbor(atom_i):  # 判断该原子是否有链接非芳香原子是为了取出芳环上连接非芳香环的，和上一个函数刚好相反
            real_match_list.append(i)
    return len(real_match_list), tuple(real_match_list)


def f_018(mol):
    """aC except as above
    这里这样写是因为我们给出了数基团的顺序，在那里会剔除重复的，所以不用担心重复
    """
    query = matching.query('[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_019(mol):
    """aN in aromatic ring"""
    query = matching.query('[n;H0;R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_020(mol):
    """aC-CH3"""
    query = matching.query('[c;H0;R;D3][C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_021(mol):
    """aC-CH2"""
    query = matching.query('[c;H0;R;D3][C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_022(mol):
    """aC-CH"""
    query = matching.query('[c;H0;R;D3][C;H1;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_023(mol):
    """aC-C"""
    query = matching.query('[c;H0;R;D3][C;H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_024(mol):
    """aC-CH=CH2"""
    query = matching.query('[c;H0;R;D3][C;H1;!R;D2]=[C;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_025(mol):
    """aC-CH=CH"""
    query = matching.query('[c;H0;R;D3][C;H1;!R;D2]=[C;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_026(mol):
    """aC-C=CH2"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D3]=[C;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_027(mol):
    """aC-C#CH"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D2]#[C;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_028(mol):
    """aC-C#C"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D2]#[C;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_029(mol):
    """OH"""
    query = matching.query('[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_030(mol):
    """aC-OH"""
    query = matching.query('[c;H0;R;D3][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_031(mol):
    """COOH"""
    query = matching.query('[C;H0;!R;D3]([O;H1;!R;D1])=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_032(mol):
    """aC-COOH"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D3]([O;H1;!R;D1])=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_033(mol):
    """CH3CO"""
    query = matching.query('[C;H3;!R;D1][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_034(mol):
    """CH2CO"""
    query = matching.query('[C;H2;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_035(mol):
    """CHCO"""
    query = matching.query('[C;H1;X4;!R][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_036(mol):
    """CCO"""
    query = matching.query('[C;H0;X4;!R][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_037(mol):
    """aC-CO"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_038(mol):
    """CHO"""
    query = matching.query('[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_039(mol):
    """aC-CHO"""
    query = matching.query('[c;H0;R;D3][C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_040(mol):
    """CH3COO"""
    query = matching.query('[C;H3;!R;D1][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_041(mol):
    """CH2COO"""
    query = matching.query('[C;H2;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_042(mol):
    """CHCOO"""
    query = matching.query('[C;H1;!R;D3][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_043(mol):
    """CCOO"""
    query = matching.query('[C;H0;!R;D4][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_044(mol):
    """HCOO"""
    query = matching.query('[C;H1;!R;D2](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_045(mol):
    """aC-COO"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_046(mol):
    """aC-OOCH"""
    query = matching.query('[C;H1;!R;D2](=[O;H0;!R;D1])[O;H0;!R;D2][c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_047(mol):
    """aC-OOC"""
    query = matching.query('[C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2][c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_048(mol):
    """COO except as above
    取消了是不是在环上的限制
    """
    query = matching.query('[C;H0;D3](=[O;H0;D1])[O;H0;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_049(mol):
    """CH3O"""
    query = matching.query('[C;H3;!R;D1]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_050(mol):
    """CH2O"""
    query = matching.query('[C;H2;!R;D2]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_051(mol):
    """CH-O"""
    query = matching.query('[C;H1;X4;!R]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_052(mol):
    """C-O"""
    query = matching.query('[C;H0;X4;!R]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_053(mol):
    """aC-O"""
    query = matching.query('[c;H0;R;D3]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_054(mol):
    """CH2NH2"""
    query = matching.query('[C;H2;!R;D2]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_055(mol):
    """CHNH2"""
    query = matching.query('[C;H1;!R;D3]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_056(mol):
    """CNH2"""
    query = matching.query('[C;H0;!R;D4]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_057(mol):
    """CH3NH"""
    query = matching.query('[C;H3;!R;D1]-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_058(mol):
    """CH2NH"""
    query = matching.query('[C;H2;!R;D2]-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_059(mol):
    """CHNH"""
    query = matching.query('[C;H1;!R;D3]-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_060(mol):
    """CH3N
    因为有f66(CH=N)、f67(C=N)，所以这里还是要求N的度为3
    """
    query = matching.query('[C;H3;!R;D1]-[N;H0;!R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_061(mol):
    """CH2N
    因为有f66(CH=N)、f67(C=N)，所以这里还是要求N的度为3
    """
    query = matching.query('[C;H2;!R;D2]-[N;H0;!R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_062(mol):
    """aC-NH2"""
    query = matching.query('[c;H0;R;D3]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_063(mol):
    """aC-NH"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_064(mol):
    """aC-N"""
    query = matching.query('[c;H0;R;D3]-[N;H0;!R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_065(mol):
    """NH2 except as above"""
    query = matching.query('[N;H2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_066(mol):
    """CH=N"""
    query = matching.query('[C;H1;!R;D2]=[N;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_067(mol):
    """C=N"""
    query = matching.query('[C;H0;X3;!R]=[N;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_068(mol):
    """CH2CN"""
    query = matching.query('[C;H2;!R;D2][C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_069(mol):
    """CHCN"""
    query = matching.query('[C;H1;!R;D3][C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_070(mol):
    """CCN"""
    query = matching.query('[C;H0;!R;D4][C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_071(mol):
    """aC-CN"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_072(mol):
    """CN except as above
    不可能在环上
    """
    query = matching.query('[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_073(mol):
    """CH2NCO"""
    query = matching.query('[C;H2;!R;D2]-[N;H0;!R;D2]=[C;H0;!R;D2]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_074(mol):
    """CHNCO"""
    query = matching.query('[C;H1;X4;!R]-[N;H0;!R;D2]=[C;H0;!R;D2]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_075(mol):
    """CNCO"""
    query = matching.query('[C;H0;X4;!R]-[N;H0;!R;D2]=[C;H0;!R;D2]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_076(mol):
    """aC-NCO"""
    query = matching.query('[c;H0;R;D3]-[N;H0;!R;D2]=[C;H0;!R;D2]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_077(mol):
    """CH2NO2"""
    query = matching.query('[C;H2;!R;D2]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_078(mol):
    """CHNO2"""
    query = matching.query('[C;H1;!R;D3]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_079(mol):
    """CNO2"""
    query = matching.query('[C;H0;!R;D4]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_080(mol):
    """aC-NO2"""
    query = matching.query('[c;H0;R;D3]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_081(mol):
    """NO2 except as above"""
    query = matching.query('[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_082(mol):
    """ONO"""
    query = matching.query('[O;H0;!R;D2][N;H0;!R;D2]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_083(mol):
    """ONO2"""
    query = matching.query('[O;H0;!R;D2][N;+]([O;-1])=O')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_084(mol):
    """HCON(CH2)2"""
    query = matching.query('[O;H0;!R;D1]=[C;H1;!R;D2][N;H0;!R;D3]([C;H2;!R;D2])[C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_085(mol):
    """HCONH(CH2)"""
    query = matching.query('[O;H0;!R;D1]=[C;H1;!R;D2][N;H1;!R;D2][C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_086(mol):
    """CONH2"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_087(mol):
    """CONHCH3"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H1;!R;D2][C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_088(mol):
    """CONHCH2"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H1;!R;D2][C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_089(mol):
    """CON(CH3)2"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H0;!R;D3]([C;H3;!R;D1])[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_090(mol):
    """CONCH3CH2"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H0;!R;D3]([C;H2;!R;D2])[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_091(mol):
    """CON(CH2)2"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H0;!R;D3]([C;H2;!R;D2])[C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_092(mol):
    """CONHCO"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H1;!R;D2][C;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_093(mol):
    """CONCO"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3][N;H0;!R;D3][C;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_094(mol):
    """aC-CONH2"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_095(mol):
    """aC-NH(CO)H"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_096(mol):
    """aC-N(CO)H"""
    query = matching.query('[c;H0;R;D3]-[N;H0;!R;D3]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_097(mol):
    """aC-CONH"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])[N;H1;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_098(mol):
    """aC-NHCO"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]-[C;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_099(mol):
    """aC-NCO"""
    query = matching.query('[c;H0;R;D3]-[N;H0;!R;D3]-[C;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_100(mol):
    """NHCONH"""
    query = matching.query('[N;H1;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_101(mol):
    """NH2CONH"""
    query = matching.query('[N;H2;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_102(mol):
    """NH2CON"""
    query = matching.query('[N;H2;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_103(mol):
    """NHCON"""
    query = matching.query('[N;H1;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_104(mol):
    """NCON"""
    query = matching.query('[N;H0;!R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_105(mol):
    """aC-NHCONH2"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_106(mol):
    """aC-NHCONH"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H1;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_107(mol):
    """NHCO except as above"""
    query = matching.query('[N;H1;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_108(mol):
    """CH2Cl"""
    query = matching.query('[C;H2;!R;D2]-[Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_109(mol):
    """CHCl"""
    query = matching.query('[C;H1;X4;!R][Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_110(mol):
    """CCl"""
    query = matching.query('[C;H0;X4;!R][Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_111(mol):
    """CHCl2"""
    query = matching.query('[C;H1;!R;D3](-[Cl])-[Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_112(mol):
    """CCl2"""
    query = matching.query('[C;H0;X4;!R](-[Cl])-[Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_113(mol):
    """CCl3"""
    query = matching.query('[C;H0;!R;D4](-[Cl])(-[Cl])-[Cl]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_114(mol):
    """CH2F"""
    query = matching.query('[C;H2;!R;D2]-[F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_115(mol):
    """CHF"""
    query = matching.query('[C;H1;X4;!R][F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_116(mol):
    """CF"""
    query = matching.query('[C;H0;X4;!R][F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_117(mol):
    """CHF2"""
    query = matching.query('[C;H1;!R;D3](-[F])-[F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_118(mol):
    """CF2"""
    query = matching.query('[C;H0;X4;!R](-[F])-[F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_119(mol):
    """CF3"""
    query = matching.query('[C;H0;!R;D4](-[F])(-[F])-[F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_120(mol):
    """CCl2F"""
    query = matching.query('F[C;H0;!R;D4](Cl)Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_121(mol):
    """HCClF"""
    query = matching.query('F[C;H1;!R;D3]Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_122(mol):
    """CClF2"""
    query = matching.query('Cl[C;H0;!R;D4](F)F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_123(mol):
    """aC-Cl"""
    query = matching.query('[c;H0;R;D3]-Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_124(mol):
    """aC-F"""
    query = matching.query('[c;H0;R;D3]-F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_125(mol):
    """aC-I"""
    query = matching.query('[c;H0;R;D3]-I')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_126(mol):
    """aC-Br"""
    query = matching.query('[c;H0;R;D3]-Br')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_127(mol):
    """I except as above"""
    query = matching.query('I')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_128(mol):
    """Br except as above"""
    query = matching.query('Br')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_129(mol):
    """F except as above"""
    query = matching.query('F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_130(mol):
    """Cl except as above"""
    query = matching.query('Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_131(mol):
    """CHNOH"""
    query = matching.query('[C;H1;!R;D2]=[N;H0;!R;D2]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_132(mol):
    """CNOH"""
    query = matching.query('[C;H0;!R]=[N;H0;!R;D2]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_133(mol):
    """aC-CHNOH"""
    query = matching.query('[c;H0;R;D3][C;H1;!R;D2]=[N;H0;!R;D2]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_134(mol):
    """OCH2CH2OH"""
    query = matching.query('[O;H0;!R;D2][C;H2;!R;D2][C;H2;!R;D2][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_135(mol):
    """OCHCH2OH"""
    query = matching.query('[O;H0;!R;D2][C;H1;!R;D3][C;H2;!R;D2][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_136(mol):
    """OCH2CHOH"""
    query = matching.query('[O;H0;!R;D2][C;H2;!R;D2][C;H1;!R;D3][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_137(mol):
    """O-OH"""
    query = matching.query('[O;H0;!R;D2][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_138(mol):
    """CH2SH"""
    query = matching.query('[C;H2;!R;D2]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_139(mol):
    """CHSH
    这里要求C是D3，是因为后面又142(-SH(except as above))
    """
    query = matching.query('[C;H1;!R;D3]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_140(mol):
    """CSH
    这里要求C是D4，是因为后面又142(-SH(except as above))
    """
    query = matching.query('[C;H0;!R;D4]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_141(mol):
    """aC-SH"""
    query = matching.query('[c;H0;R;D3]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_142(mol):
    """SH except as above"""
    query = matching.query('[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_143(mol):
    """CH3S"""
    query = matching.query('[C;H3;!R;D1]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_144(mol):
    """CH2S"""
    query = matching.query('[C;H2;!R;D2]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_145(mol):
    """CHS"""
    query = matching.query('[C;H1;X4;!R]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_146(mol):
    """CS"""
    query = matching.query('[C;H0;X4;!R]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_147(mol):
    """aC-S-"""
    query = matching.query('[c;H0;R;D3]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_148(mol):
    """SO"""
    query = matching.query('[S;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_149(mol):
    """SO2"""
    query = matching.query('[S;H0;!R;D4](=[O;H0;!R;D1])(=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_150(mol):
    """SO3(sulfite)"""
    query = matching.query('[O;H0;!R;D2][S;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_151(mol):
    """SO3(sulfonate)"""
    query = matching.query('[O;H0;!R;D2][S;H0;!R;D4](=[O;H0;!R;D1])(=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_152(mol):
    """SO4(sulfate)"""
    query = matching.query('[O;H0;!R;D2][S;H0;!R;D4](=[O;H0;!R;D1])(=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_153(mol):
    """aC-SO"""
    query = matching.query('[c;H0;R;D3][S;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_154(mol):
    """aC-SO2"""
    query = matching.query('[c;H0;R;D3][S;H0;!R;D4](=[O;H0;!R;D1])(=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


# todo 含磷化合物太复杂了，以后再检查吧
def f_155(mol):
    """PH(phosphine)"""
    query = matching.query('[P;H1;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_156(mol):
    """P(phosphine)"""
    query = matching.query('[P;H0;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_157(mol):
    """PO3(phosphite)"""
    query = matching.query('[O;D2;H0][P;H0;D3]([O;D2;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_158(mol):
    """PHO3(phosphonate)"""
    query = matching.query('[O;D2;H0][P;H1;D3](=[O;D1;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_159(mol):
    """PO3(phosphonate)"""
    query = matching.query('[O;D2;H0][P;H0;D4](=[O;D1;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_160(mol):
    """PHO4(phosphate)"""
    query = matching.query('[O;D2;H0][P;H0;D4]([O;H1;D1])(=[O;D1;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_161(mol):
    """PO4(phosphate)"""
    query = matching.query('[O;D2;H0][P;H0;D4]([O;H0;D2])(=[O;D1;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_162(mol):
    """aC-PO4"""
    query = matching.query('[c;H0;R][O;D2;H0][P;H0;D4]([O;H0;D2])(=[O;D1;H0])[O;D2;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_163(mol):
    """aC-P"""
    query = matching.query('[c;H0;R][P;H0;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_164(mol):
    """CO3(carbonate)"""
    query = matching.query('[O;H0;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_165(mol):
    """C2H3O"""
    query = matching.query('[C;H2;R;D2]1[O;H0;R;D2][C;H1;R;D3]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_166(mol):
    """C2H2O"""
    # Both 1,1- and 1,2-disubstituted epoxides have two remaining hydrogens.
    query = matching.query('[C;H2;X4]1[O;H0;D2][C;H0;X4]1')
    vicinal = matching.query('[C;H1;X4]1[O;H0;D2][C;H1;X4]1')
    match_list = mol.GetSubstructMatches(query) + mol.GetSubstructMatches(vicinal)
    return len(match_list), match_list


def f_167(mol):
    """C2HO"""
    query = matching.query('[C;H1;X4]1[O;H0;D2][C;H0;X4]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_168(mol):
    """CH2(cyclic)"""
    query = matching.query('[C;H2;R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_169(mol):
    """CH(cyclic)"""
    query = matching.query('[C;H1;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_170(mol):
    """C(cyclic)"""
    query = matching.query('[C;H0;X4;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_171(mol):
    """CH=CH(cyclic)"""
    query = matching.query('[C;H1;D2]=[C;H1;R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_172(mol):
    """CH=C(cyclic)"""
    query = matching.query('[C;H1;D2]@&=[C;H0;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_173(mol):
    """C=C(cyclic)"""
    query = matching.query('[C;H0]@&=[C;H0;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_174(mol):
    """CH2=C(cyclic)"""
    query = matching.query('[C;H2;D1]=[C;H0;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_175(mol):
    """NH(cyclic)"""
    query = matching.query('[N,n;+0;H1;D2;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_176(mol):
    """N(cyclic)"""
    query = matching.query('[N;H0;D3;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_177(mol):  # todo 芳香性
    """CH=N(cyclic)"""
    # '[C,c;H1]=,:[N,n;H0;D2;R]'
    query1 = matching.query('[C;H1]=[N;H0;D2;R]')
    match_list = mol.GetSubstructMatches(query1)
    return len(match_list), match_list


def f_178(mol):  # todo 芳香性
    """C=N(cyclic)"""
    query = matching.query('[C;H0]=[N;H0;D2;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_179(mol):
    """O(cyclic)"""
    query = matching.query('[O,o;+0;H0;D2;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_180(mol):
    """CO(cyclic)"""
    query = matching.query('[C;H0;R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_181(mol):  # todo 芳香性
    """S(cyclic)"""
    query = matching.query('[S,s;H0;D2;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_182(mol):  # todo 芳香性
    """SO2(cyclic)"""
    query = matching.query('[O;H0;D1;!R]=[S,s;H0;D4;R]=[O;H0;D1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


# todo 183-220都没有官方的例子
def f_183(mol):
    """>NH"""
    query = matching.query('[N;+0;H1;D2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_184(mol):
    """-O-"""
    query = matching.query('[O;H0;D2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_185(mol):
    """-S-"""
    query = matching.query('[S;H0;D2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_186(mol):
    """>CO"""
    query = matching.query('[C;H0;D3;!R]=[O;H0;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_187(mol):
    """PO2"""
    query = matching.query('[O;H0;!R][P;!R][O;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_188(mol):
    """CH-N"""
    query = matching.query('[C;H1;X4;!R]-[N;H0;!R;D3;+0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_189(mol):
    """SiHO"""
    query = matching.query('[Si;H1;!R]=[O;H0;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_190(mol):
    """SiO"""
    query = matching.query('[Si;H0;!R]=[O;H0;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_191(mol):
    """SiH2"""
    query = matching.query('[Si;H2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_192(mol):
    """SiH1"""
    query = matching.query('[Si;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_193(mol):
    """Si"""
    query = matching.query('[Si;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_194(mol):
    """(CH3)3N"""
    query = matching.query('[C;H3][N;!R]([C;H3])[C;H3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_195(mol):
    """N=N"""
    query = matching.query('[N;H0;!R]=[N;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_196(mol):
    """Ccyc=N-"""
    query = matching.query('[C;H0;R]=[N;H0;D2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_197(mol):
    """Ccyc=CH-"""
    query = matching.query('[C;H0;R]=[C;H1;D2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_198(mol):
    """Ccyc=NH"""
    query = matching.query('[C;H0;R]=[N;H1;D1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_199(mol):
    """N=O"""
    query = matching.query('[N;H0;!R]=[O;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_200(mol):
    """Ccyc=C"""
    query = matching.query('[C;H0;R]=[C;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_201(mol):
    """P=O"""
    query = matching.query('[P;H0;!R]=[O;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_202(mol):
    """N=N"""
    query = matching.query('[N;H0;!R]=[N;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_203(mol):
    """C=NH"""
    query = matching.query('[C;H0;!R]=[N;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_204(mol):
    """>C=S"""
    query = matching.query('[C;H0;!R;D3]=[S;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_205(mol):
    """aC-CON"""
    query = matching.query('[c]!@&-[C](=[O;H0;D1])[N;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_206(mol):
    """aC=O"""
    query = matching.query('[c]!@&=[O;H0;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_207(mol):
    """aN-"""
    query = matching.query('[n;H0;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_208(mol):
    """-Na"""
    query = matching.query('[Na]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_209(mol):
    """-K"""
    query = matching.query('[K]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_210(mol):
    """HCONH"""
    query = matching.query('[C;H1;!R](=[O;H0;D1])[N;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_211(mol):
    """CHOCH"""
    query = matching.query('[C;H1;!R](=[O;H0;D1])[C;H1;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_212(mol):
    """C2O"""
    query = matching.query('[C;H0;R]1[O;H0;R][C;H0;R]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_213(mol):
    """SiH3"""
    query = matching.query('[Si;H3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_214(mol):  # todo ?
    """SiH2O"""
    query = matching.query('[Si;H2;!R][O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_215(mol):
    """CH=C=CH"""
    query = matching.query('[C;H1;!R]=[C;H0;!R]=[C;H1;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_216(mol):
    """CH=C=C"""
    query = matching.query('[C;H1;!R]=[C;H0;!R]=[C;H0;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_217(mol):
    """OP(=S)O"""
    query = matching.query('[O;H0][P;H0](=[S;H0])[O;H0]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_218(mol):
    # Preserve the fingerprint slot for unassigned atoms; no fitted coefficients.
    """R"""
    query = matching.query('[*]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_219(mol):
    """CF2cyc"""
    query = matching.query('[F][C;H0;R][F]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def f_220(mol):
    """CFcyc"""
    query = matching.query('[F][C;H0;X4;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list
