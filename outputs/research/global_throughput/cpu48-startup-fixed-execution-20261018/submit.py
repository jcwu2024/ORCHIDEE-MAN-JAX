"""One invocation only. Any transport uncertainty requires read-only reconciliation."""
import json
from remote_ops import OUT, REMOTE_OUT, remote, copy


def main():
    path = OUT / 'authorization-ledger.json'
    ledger = json.loads(path.read_text(encoding='utf-8'))
    assert ledger['submission_count'] == 0 and ledger['remaining'] == 1
    assert ledger['state'] == 'deployed_pending_single_submit'
    assert not (OUT/'submission-attempt-started.json').exists()
    assert json.loads((OUT/'deployment-receipt.json').read_text())['clean_detached']
    copy(OUT/'submit-once.sh', REMOTE_OUT+'/submit-once.sh')
    (OUT/'submission-attempt-started.json').write_text(json.dumps({'remote_script':REMOTE_OUT+'/submit-once.sh','no_retry':True,'ambiguity_requires_readonly_reconciliation':True},indent=2)+'\n')
    ledger.update(submission_count=1,remaining=0,state='single_attempt_claimed_receipt_pending')
    path.write_text(json.dumps(ledger,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    # This claim is durable before any sbatch side effect.
    copy(path,REMOTE_OUT+'/authorization-ledger.json')
    stdout,stderr,code=remote("bash '"+REMOTE_OUT+"/submit-once.sh'\n",'single-submission',check=False)
    ledger.update(submission_wrapper_exit=code,state='receipt_needs_readonly_reconciliation' if code else 'submitted')
    jobs=[line.split('=',1)[1] for line in stdout.splitlines() if line.startswith('durable_job_id=')]
    if len(jobs)==1 and jobs[0].isdigit():
        ledger['job_id']=jobs[0]
    path.write_text(json.dumps(ledger,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    copy(path,REMOTE_OUT+'/authorization-ledger.json')
    print(stdout)
    if code:
        print(stderr)


if __name__=='__main__':
    main()
