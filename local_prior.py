from local_study import run

MODES = ['flock','science','ensemble','fixed_flock','fixed_science','fixed_ensemble',
         'survey11','survey22','survey33']

if __name__=='__main__':
    run(MODES,range(70000,70064),'prior')
