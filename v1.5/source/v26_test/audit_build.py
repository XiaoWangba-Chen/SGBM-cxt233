# Standalone correctness binary using the same CMake object files and compile flags.
import pathlib,subprocess,shlex,difflib
E=pathlib.Path(__file__).resolve().parent
B=E/'build'; D=B/'CMakeFiles/custom_benchmark.dir'
flags=sum([shlex.split(l.split(' = ',1)[1]) for l in (D/'flags.make').read_text().splitlines() if l.startswith('CXX_')],[])
cmd=shlex.split((D/'link.txt').read_text())
diff=''
for stem in ['main','stereo_depth_adapter']:
 s=pathlib.Path('v1.5/source/'+stem+'.cpp').read_text()
 if stem=='main':
  t=s.replace('std::cout','audit_csv').replace('int main(', '#include <sstream>\nstatic std::ostringstream audit_csv;\nint main(').replace('reference_dir != nullptr || q4dir!=nullptr','true')
  pos=t.index('        if(q4dir){')
  t=t[:pos]+'''        {
            const auto& dp=adapter.last_profile();
            for(const auto& m:{dp.disparity,dp.right_disparity,dp.lr_decisions}){
                if(!m.isContinuous()||m.empty())return 42;
                std::cout.write((const char*)m.data,m.total()*m.elemSize());
            }
            for(auto n:std::array<uint64_t,7>{output.sampled_pixels,output.matched_pixels,output.valid_returns,dp.left_positive,dp.right_outside,dp.lr_candidates,dp.lr_rejected})
                std::cout.write((const char*)&n,sizeof(n));
            for(const auto& pt:output.hit_points_c0)
                std::cout.write((const char*)pt.data(),3*sizeof(float));
        }
'''+t[pos:]
 else:
  t=s
  t=s.replace('auto post=[&]', 'cv::Mat raw[2]; auto post=[&]').replace('workspace.prepare(disparity.total(), optimized);','''if(disparity.type()!=CV_16S || disparity.total()!=816*608)
                        throw std::runtime_error("invalid raw disparity");
                    raw[min_d==right_min]=disparity.clone();
                    workspace.prepare(disparity.total(), optimized);''').replace('profile.worker_wait_ms=measured.worker_wait_ms;', '''for(const auto& m:raw){
                    if(m.empty()||!m.isContinuous())throw std::runtime_error("missing snapshot");
                    std::cout.write((const char*)m.data,m.total()*2);
                }
                profile.worker_wait_ms=measured.worker_wait_ms;''')
 assert t!=s
 diff+=''.join(difflib.unified_diff(s.splitlines(True),t.splitlines(True),stem+'.cpp','audit_'+stem+'.cpp'))
 f=B/('audit_'+stem+'.cpp');f.write_text(t)
 subprocess.run([cmd[0],*flags,'-c',str(f),'-o',stem+'.o'],cwd=B,check=True)
 cmd[cmd.index('CMakeFiles/custom_benchmark.dir/'+stem+'.cpp.o')]=stem+'.o'
(E/'audit.diff').write_text(diff)
cmd[cmd.index('custom_benchmark')]='audit'
subprocess.run(cmd,cwd=B,check=True)
