"""Run the preselected coverage and noise comparisons on both fixed flight programs."""
from imaging_audit import freeze,run,HELD

POLICIES = ('short','long')

if __name__=='__main__':
    freeze(HELD,POLICIES)
    run(HELD,POLICIES,'held')
