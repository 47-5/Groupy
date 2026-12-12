"""Second-order MG group matchers."""

from groupy import matching


def s_001(mol):
    """(CH3)2CH"""
    query = matching.query('[C;H3;!R;D1][C;H1;!R;D3][C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_002(mol):
    """(CH3)3C"""
    query = matching.query('[C;H3;!R;D1][C;H0;!R;D4]([C;H3;!R;D1])[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_003(mol):  # todo 能不能把多余的原子去掉？ 好像没有必要
    """CH(CH3)CH(CH3)"""
    query = matching.query('[*]-[C;H1;!R;D3]([C;H3;!R;D1])[C;H1;!R;D3]([C;H3;!R;D1])-[*]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_004(mol):  # todo 能不能把多余的原子去掉
    """CH(CH3)C(CH3)2"""
    query = matching.query('[*]-[C;H1;!R;D3]([C;H3;!R;D1])[C;H0;!R;D4]([*])([C;H3;!R;D1])[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_005(mol):  # todo 能不能把多余的原子去掉
    """C(CH3)2C(CH3)2"""
    query = matching.query('[*]-[C;H0;!R;D4]([C;H3;!R;D1])([C;H3;!R;D1])[C;H0;!R;D4]([*])([C;H3;!R;D1])[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_006(mol):
    """CHn=CHm-CHp=CHk k,m,n,p=0,1,2"""
    query = matching.query('[C;!R]=[C;!R]-[C;!R]=[C;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_007(mol):
    """CH3-CHm=CHn   m,n=0,1,2"""
    query = matching.query('[C;H3;!R;D1]-[C;!R]=[C;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_008(mol):
    """CH2-CHm=CHn   m,n=0,1,2"""
    query = matching.query('[C;H2;!R;D2]-[C;!R]=[C;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_009(mol):
    """CHp-CHm=CHn   p=0,1 m,n=0,1,2"""
    query = matching.query('[C;H0,H1;X4;!R]-[C;!R]=[C;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_010(mol):
    """CHCHO or CCHO"""
    query = matching.query('[C;H0,H1;X4;!R]-[C;H1;!R;D2]=[O;H0;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_011(mol):
    """CH3COCH2"""
    query = matching.query('[C;H3;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_012(mol):
    """CH3COCH or CH3COC"""
    query = matching.query('[C;H3;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H1,H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_013(mol):
    """CHCOOH or CCOOH"""
    query = matching.query('[O;H1;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H1,H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_014(mol):
    """CH3COOCH or CH3COOC"""
    query = matching.query('[C;H3;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H0;!R;D2]-[C;H1,H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_015(mol):
    """CO-O-CO"""
    query = matching.query('[O;H0;!R;D1]=[C;H0;!R;D3]-[O;H0;!R;D2]-[C;H0;!R;D3]=[O;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_016(mol):
    """CHOH"""
    query = matching.query('[C;H1;X4;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_017(mol):
    """COH"""
    query = matching.query('[C;H0;X4;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_018(mol):
    """CH3COCHnOH   n=0,1,2"""
    query = matching.query('[C;H3;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])[C;H0,H1,H2;X4;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_019(mol):
    """NCCHOH or NCCOH"""
    query = matching.query('[N;H0;!R;D1]#[C;H0;!R;D2][C;H0,H1;X4;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_020(mol):
    """OH-CHn-COO   n=0,1,2"""
    query = matching.query('[O;H1;!R;D1]-[C;H0,H1,H2;X4;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_021(mol):
    """CHm(OH)CHn(OH)   m,n=0,1,2"""
    query = matching.query('[O;H1;!R;D1]-[C;X4;!R]-[C;X4;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_022(mol):
    """CHm(OH)CHn(NHp)   m,n,p=0,1,2"""
    query = matching.query('[O;H1;!R;D1]-[C;H0,H1,H2;X4;!R]-[C;H0,H1,H2;X4;!R]-[N;H0,H1,H2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_023(mol):
    """CHm(NH2)CHn(NH2)   m,n=0,1,2"""
    query = matching.query('[N;H2;!R;D1]-[C;X4;!R]-[C;X4;!R]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_024(mol):
    """CHm(NH)CHn(NH2)   m,n=1,2"""
    query = matching.query('[N;H1;!R;D2]-[C;H1,H2;X4;!R]-[C;H1,H2;X4;!R]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_025(mol):
    """H2NCOCHnCHmCONH2   m,n=1,2"""
    query = matching.query(
        '[N;H2;!R;D1]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H1,H2;X4;!R]-[C;H1,H2;X4;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_026(mol):
    """CHm(NHn)-COOH   m,n=0,1,2"""
    query = matching.query('[N;H0,H1,H2;!R]-[C;H0,H1,H2;X4;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_027(mol):
    """HOOC-CHn-COOH   n=1,2"""
    query = matching.query(
        '[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_028(mol):
    """HOOC-CHn-CHm-COOH   m,n=1,2"""
    query = matching.query(
        '[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])-[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_029(mol):
    """HO-CHn-COOH   n=1,2"""
    query = matching.query('[O;H1;!R;D1]-[C;H1,H2;X4;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_030(mol):
    """NH2-CHn-CHm-COOH   m,n=1,2"""
    query = matching.query('[C;H1,H2;!R]([N;H2;!R;D1])-[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_031(mol):
    """CH3-O-CHn-COOH   n=1,2"""
    query = matching.query('[C;H3;!R;D1]-[O;H0;!R;D2]-[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_032(mol):
    """HS-CH-COOH"""
    query = matching.query('[S;H1;!R;D1][C;H1;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_033(mol):
    """HS-CHn-CHm-COOH   m,n=1,2"""
    query = matching.query('[C;H1,H2;!R]([S;H1;!R;D1])-[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_034(mol):
    """NC-CHn-CHm-CN   m,n=1,2"""
    query = matching.query('[C;H1,H2;!R]([C;H0;!R;D2]#[N;H0;!R;D1])-[C;H1,H2;!R]([C;H0;!R;D2]#[N;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_035(mol):
    """OH-CHn-CHm-CN   m,n=1,2"""
    query = matching.query('[C;H1,H2;!R]([O;H1;!R;D1])-[C;H1,H2;!R]([C;H0;!R;D2]#[N;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_036(mol):
    """HS-CHn-CHm-SH   m,n=1,2"""
    query = matching.query('[C;H1,H2;!R]([S;H1;!R;D1])-[C;H1,H2;!R]([S;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_037(mol):
    """COO-CHn-CHm-OOC   m,n=1,2"""
    query = matching.query(
        '[C;H1,H2;!R]([O;H0;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1]))-[C;H1,H2;!R]([O;H0;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1]))')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_038(mol):
    """OOC-CHn-CHm-COO   m,n=1,2"""
    query = matching.query(
        '[C;H1,H2;!R]([C;H0;D3;!R](=[O;H0;!R;D1])[O;H0;!R;D2])-[C;H1,H2;!R]([C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_039(mol):
    """NC-CHn-COO   n=1,2"""
    query = matching.query('[C;H1,H2;!R]([C;H0;!R;D2]#[N;H0;!R;D1])([C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_040(mol):
    """COCHnCOO   n=1,2"""
    query = matching.query('[C;H1,H2;!R]([C;H0;!R;D3](=[O;H0;!R;D1]))([C;H0;D3;!R](=[O;H0;!R;D1])[O;H0;!R;D2])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_041(mol):
    """CHm-O-CHn=CHp   m,n,p=0,1,2,3"""
    query = matching.query('[C;X4;!R]-[O;H0;!R;D2]-[C;!R]=[C;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_042(mol):
    """CHm=CHn-F   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_043(mol):
    """CHm=CHn-Br   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-Br')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_044(mol):
    """CHm=CHn-I   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-I')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_045(mol):
    """CHm=CHn-Cl   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_046(mol):
    """CHm=CHn-CN   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_047(mol):
    """CHm=CHn-COO-CHp   m,n,p=0,1,2,3"""
    query = matching.query(
        '[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-[C;H0;!R](=[O;H0;D1;!R])[O;H0;!R;D2]-[C;H0,H1,H2,H3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_048(mol):
    """CHm=CHn-CHO   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_049(mol):
    """CHm=CHn-COOH   m,n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_050(mol):
    """aC-CHn-X   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[F,Cl,Br,I]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_051(mol):
    """aC-CHn-NHm   n=1,2 m=0,1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[N;H0,H1,H2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_052(mol):
    """aC-CHn-O-   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_053(mol):
    """aC-CHn-OH   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_054(mol):
    """aC-CHn-CN   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_055(mol):
    """aC-CHn-CHO   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_056(mol):
    """aC-CHn-SH   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_057(mol):
    """aC-CHn-COOH   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_058(mol):
    """aC-CHn-CO-   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_059(mol):
    """aC-CHn-S-   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_060(mol):
    """aC-CHn-OOC-H   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]([O;H0;!R;D2][C;H1;!R;D2](=[O;H0;!R;D1]))')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_061(mol):
    """aC-CHn-NO2   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_062(mol):
    """aC-CHn-CONH2   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_063(mol):
    """aC-CHn-OOC   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]([O;H0;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1]))')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_064(mol):
    """aC-CHn-COO   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[C;H1,H2;!R]([C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_065(mol):
    """aC-SO2-OH   n=1,2"""
    query = matching.query('[c;H0;R;D3]-[S;H0;!R;D4](=[O;H0;!R;D1])(=[O;H0;!R;D1])[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_066(mol):
    """aC-CH(CH3)2"""
    query = matching.query('[c;H0;R;D3][C;H1;!R;D3]([C;H3;!R;D1])([C;H3;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_067(mol):
    """aC-C(CH3)3"""
    query = matching.query('[c;H0;R;D3][C;H0;!R;D4]([C;H3;!R;D1])([C;H3;!R;D1])([C;H3;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_068(mol):
    """aC-CF3"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D4](F)(F)F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_069(mol):  # todo 芳香性
    """(CHn=C)(cyclic)-CHO   n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_070(mol):  # todo 芳香性
    """(CHn=C)(cyclic)-COO-CHm   m,n=0,1,2,3"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H0;!R;D2]-[C;H0,H1,H2,H3;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_071(mol):  # todo 芳香性
    """(CHn=C)(cyclic)-CO-   n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_072(mol):  # todo 芳香性
    """(CHn=C)cyc-CH3, n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_073(mol):  # todo 芳香性
    """(CHn=C)cyc-CH2, n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_074(mol):  # todo 芳香性
    """(CHn=C)(cyclic)-CN   n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_075(mol):  # todo 芳香性
    """(CHn=C)(cyclic)-Cl   n=0,1,2"""
    query = matching.query('[C;H0,H1,H2;R]=[C;H0;R;D3]-Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_076(mol):
    """CHcyc-CH3"""
    query = matching.query('[C;H1;R;D3][C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_077(mol):
    """CHcyc-CH2"""
    query = matching.query('[C;H1;R;D3][C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_078(mol):
    """CHcyc-CH"""
    query = matching.query('[C;H1;R;D3]-[C;H1;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_079(mol):
    """CHcyc-C"""
    query = matching.query('[C;H1;R;D3]-[C;H0;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_080(mol):
    """CHcyc-CH=CHn   n=1,2"""
    query = matching.query('[C;H1;R;D3][C;H1;!R;D2]=[C;H1,H2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_081(mol):
    """CHcyc-C=CHn n=1,2"""
    query = matching.query('[C;H1;R;D3][C;H0;!R;D3]=[C;H1,H2;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_082(mol):
    """CHcyc-Cl"""
    query = matching.query('[C;H1;R;D3]-Cl')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_083(mol):
    """CHcyc-F"""
    query = matching.query('[C;H1;R;D3]-F')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_084(mol):
    """CHcyc-OH"""
    query = matching.query('[C;H1;R;D3]-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_085(mol):
    """CHcyc-NH2"""
    query = matching.query('[C;H1;R;D3]-[N;H2;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_086(mol):
    """CHcyc-NH-CHn   n=0,1,2,3"""
    query = matching.query('[C;H1;R;D3]-[N;H1;!R;D2]-[C;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_087(mol):
    """CHcyc-N-CHn   n=0,1,2,3"""
    query = matching.query('[C;H1;R;D3]-[N;H0;!R;D3]-[C;X4;!R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_088(mol):
    """CHcyc-SH"""
    query = matching.query('[C;H1;R;D3]-[S;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_089(mol):
    """CHcyc-CN"""
    query = matching.query('[C;H1;R;D3]-[C;H0;!R;D2]#[N;H0;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_090(mol):
    """CHcyc-COOH"""
    query = matching.query('[C;H1;R;D3](-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_091(mol):
    """CHcyc-CO-"""
    query = matching.query('[C;H1;R;D3][C;H0;!R;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_092(mol):
    """CHcyc-NO2"""
    query = matching.query('[C;H1;R;D3]-[N;+]([O;-])=[O]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_093(mol):
    """CHcyc-S-"""
    query = matching.query('[C;H1;R;D3]-[S;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_094(mol):
    """CHcyc-CHO"""
    query = matching.query('[C;H1;R;D3]-[C;H1;!R;D2](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_095(mol):
    """CHcyc-O-"""
    query = matching.query('[C;H1;R;D3]-[O;H0;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_096(mol):
    """CHcyc-OOCH"""
    query = matching.query('[C;H1;R;D3]([O;H0;!R;D2][C;H1;!R;D2](=[O;H0;!R;D1]))')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_097(mol):
    """CHcyc-COO"""
    query = matching.query('[C;H1;R;D3]([C;H0;!R;D3](=[O;H0;!R;D1])[O;H0;!R;D2])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_098(mol):
    """CHcyc-OOC"""
    query = matching.query('[C;H1;R;D3]([O;H0;!R;D2][C;H0;!R;D3](=[O;H0;!R;D1]))')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_099(mol):
    """Ccyc-CH3
    环上的C要求D4是因为前面有s72
    """
    query = matching.query('[C;H0;R;D4][C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_100(mol):
    """Ccyc-CH2
    环上的C要求D4是因为前面有s73
    """
    query = matching.query('[C;H0;R;D4][C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_101(mol):
    """Ccyc-OH"""
    query = matching.query('[C;H0;R;D4][O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_102(mol):
    """>Ncyc-CH3"""
    query = matching.query('[N,n;H0;D3;R]-[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_103(mol):
    """>Ncyc-CH2"""
    query = matching.query('[N,n;H0;D3;R]-[C;H2;!R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def _substituted_ring(mol, positions, *, pyridine=False):
    # SI positions start at 1 (the N in pyridine). An open six-atom path
    # would also match segments of larger aromatic rings.
    atoms = []
    for position in range(1, 7):
        if pyridine and position == 1:
            atom = '[n;H0;D2]'
        elif position in positions:
            atom = '[c;H0;D3]'
        else:
            atom = '[c;H1;D2]'
        if position == 1:
            atom += '1'
        elif position == 6:
            atom += ':1'
        if position in positions:
            atom += '(-[!a;!R])'
        atoms.append(atom)
    query = matching.query(':'.join(atoms))
    matches = mol.GetSubstructMatches(query)
    return len(matches), matches


def s_104(mol):
    """AROMRINGs1s2"""
    return _substituted_ring(mol, (1, 2))


def s_105(mol):
    """AROMRINGs1s3"""
    return _substituted_ring(mol, (1, 3))


def s_106(mol):
    """AROMRINGs1s4"""
    return _substituted_ring(mol, (1, 4))


def s_107(mol):
    """AROMRINGs1s2s3"""
    return _substituted_ring(mol, (1, 2, 3))


def s_108(mol):
    """AROMRINGs1s2s4"""
    return _substituted_ring(mol, (1, 2, 4))


def s_109(mol):
    """AROMRINGs1s3s5"""
    return _substituted_ring(mol, (1, 3, 5))


def s_110(mol):
    """AROMRINGs1s2s3s4"""
    return _substituted_ring(mol, (1, 2, 3, 4))


def s_111(mol):
    """AROMRINGs1s2s3s5"""
    return _substituted_ring(mol, (1, 2, 3, 5))


def s_112(mol):
    """AROMRINGs1s2s4s5"""
    return _substituted_ring(mol, (1, 2, 4, 5))


def s_113(mol):
    """PYRIDINEs2"""
    return _substituted_ring(mol, (2,), pyridine=True)


def s_114(mol):
    """PYRIDINEs3"""
    return _substituted_ring(mol, (3,), pyridine=True)


def s_115(mol):
    """PYRIDINEs4"""
    return _substituted_ring(mol, (4,), pyridine=True)


def s_116(mol):
    """PYRIDINEs2s3"""
    return _substituted_ring(mol, (2, 3), pyridine=True)


def s_117(mol):
    """PYRIDINEs2s4"""
    return _substituted_ring(mol, (2, 4), pyridine=True)


def s_118(mol):
    """PYRIDINEs2s5"""
    return _substituted_ring(mol, (2, 5), pyridine=True)


def s_119(mol):
    """PYRIDINEs2s6"""
    return _substituted_ring(mol, (2, 6), pyridine=True)


def s_120(mol):
    """PYRIDINEs3s4"""
    return _substituted_ring(mol, (3, 4), pyridine=True)


def s_121(mol):
    """PYRIDINEs3s5"""
    return _substituted_ring(mol, (3, 5), pyridine=True)


def s_122(mol):
    """PYRIDINEs2s3s6"""
    return _substituted_ring(mol, (2, 3, 6), pyridine=True)


def s_123(mol):
    """(CHn=CHm)cyc-COOH"""
    query = matching.query('[C;R]@&=[C;R]!@&-[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H1;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_124(mol):
    """AROMRINGs1s2s3s4s5"""
    return _substituted_ring(mol, (1, 2, 3, 4, 5))


def s_125(mol):
    """aC-NHCOCH2N"""
    query = matching.query('[c;H0;R;D3]!@&-[N;H1]-[C;H0](=[O;H0;D1])[C;H2][N]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_126(mol):
    """(N=C)cyc-CH3"""
    query = matching.query('[N;R]@&=[C;R]!@&-[C;H3;!R;D1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_127(mol):
    """aC-CONH(CH2)2N"""
    query = matching.query('[c]!@&-[C](=[O;H0;D1])[N;H1][C;H2][C;H2][N]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_128(mol):  # todo 原文128、129、130完全一样，不知道怎么回事
    """aC-SO2NHn   n=0,1,2"""
    query = matching.query('[c]!@&-[S](=[O;H0;D1])(=[O;H0;D1])[N;H0,H1,H2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_129(mol):  # todo 原文128、129、130完全一样，不知道怎么回事
    """aC-SO2NHn   n=0,1,2"""
    query = matching.query('[c]!@&-[S](=[O;H0;D1])(=[O;H0;D1])[N;H0,H1,H2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def s_130(mol):  # todo 原文128、129、130完全一样，不知道怎么回事
    """aC-SO2NHn   n=0,1,2"""
    query = matching.query('[c]!@&-[S](=[O;H0;D1])(=[O;H0;D1])[N;H0,H1,H2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list
