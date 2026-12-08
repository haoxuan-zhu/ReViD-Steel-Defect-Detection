def family(view):
    if view.startswith('whole/'):return 'whole'
    if view.startswith('gamma'):return 'photometric'
    assert view.startswith('tile'),view
    return 'tiles'
