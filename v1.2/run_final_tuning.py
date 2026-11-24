from run_bench import run
for backend in ['clbt','clblock']:
 for tile in [8,16,32,64]:run(f'final-tune-{backend}-tile{tile}',backend,tile=tile,compact=int(backend=='clblock'))
