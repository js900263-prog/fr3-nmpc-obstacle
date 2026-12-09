"""기존 프로젝트 자산을 그대로 찾습니다. XML 생성/복사/수정은 하지 않습니다."""
from pathlib import Path

XML_NAME = 'dual_panda_same_direction_torque.xml'


def find_project_root(start=None):
    """STEP3 폴더가 프로젝트 바로 아래 또는 STEP1 폴더 안에 있어도 탐색."""
    here=Path(start or __file__).resolve()
    if here.is_file():here=here.parent
    for parent in (here,*here.parents):
        if parent.name=='NMPCC_OBS_DYNAMIC':return parent
    return None


def resolve_xml(explicit=None,start=None):
    """명시한 --xml 경로가 최우선. 자동 탐색은 첨부 기존 코드의 경로 우선."""
    if explicit:
        path=Path(explicit).expanduser().resolve()
        if not path.is_file():raise FileNotFoundError(f'지정한 XML이 없습니다: {path}')
        return path
    project=find_project_root(start)
    candidates=[]
    if project is not None:
        candidates += [project.parent/'NMPCC_OBS'/'assets'/XML_NAME,project/'assets'/XML_NAME]
    else:
        here=Path(start or __file__).resolve()
        if here.is_file():here=here.parent
        for parent in (here,*here.parents):
            candidates += [parent/'NMPCC_OBS'/'assets'/XML_NAME,parent/'assets'/XML_NAME]
    for path in candidates:
        if path.is_file():return path.resolve()
    tried='\n'.join(str(p) for p in candidates)
    raise FileNotFoundError('기존 XML을 자동으로 찾지 못했습니다. --xml로 실제 경로를 지정하세요.\n확인한 경로:\n'+tried)


def default_result_directory(mode):
    """프로젝트 루트 아래에 실행모드별 결과 디렉터리 경로를 만든다."""
    project=find_project_root()
    base=project if project is not None else Path(__file__).resolve().parent
    return base/'My_simulation_results'/'STEP3_distance_only_P4_HOTFIX_v3'/mode
