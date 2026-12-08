# 模块说明：按 view_id 将视图划分为整图、光度增强和切片三类，供支持评分使用。
def family(view):
    if view.startswith('whole/'):return 'whole'
    if view.startswith('gamma'):return 'photometric'
    assert view.startswith('tile'),view
    return 'tiles'
