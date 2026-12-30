"""Generate a local replay of the original active mineral statements, no model changes.

The source isn't redistributed. Read it at two pinned paths on the workstation.
The emitted Fortran uses one point, the observed mineral branch, one full tile,
the supplied lookup tables after infiltration, and the unchanged units.
"""

import argparse
from pathlib import Path

from ..renewal import matrix

SNOW = "648551008c5cc6baa0ecf74881ee465de31cbff6f1fe80876cb3fe76e9a033f9"


def extract(root, name, pin):
    content = matrix.read(root / "fortran_source/ORCHIDEE/src_sechiba" / name, pin)
    lines = content.decode("latin-1").splitlines()

    def part(lo, hi):
        return "\n".join(s.split("!", 1)[0].rstrip() for s in lines[lo - 1 : hi] if s.split("!", 1)[0].strip())

    return part


def hydrol(root):
    src = extract(root, "hydrol.f90", matrix.SOURCE)
    return f"""program replay_soil
implicit none
integer,parameter :: kjpindex=1,nslm=11, jst=4, ins=jst, imin=1, imax=51, r_std=kind(1d0)
integer :: ji,jsl,i,n,j,njsc(1),hist(11)
real(8),parameter :: one_day=86400d0,dt_sechiba=1800d0,trois=3d0,huit=8d0,zero=0d0,un=1d0,deux=2d0,w_time=1d0
real(8) :: a_lin(50,11,1),b_lin(50,11,1),d_lin(50,11,1),k_lin(51,11,1),kfact_root(1,11,4)
real(8) :: x,mc_used,mc(1,11,4),profil_froz_hydro_ns(1,11,4),mcr(12),mcs(1),liquid(11)
real(8) :: a(1,11), b(1,11), d(1,11), k(1,11),e(1,11),f(1,11),g1(1,11),ep(1,11),fp(1,11),gp(1,11)
real(8) :: temp3,temp4,tmat(1,11,3),rhs(1,11),mcl(1,11,4),dz(11),bet(1),gam(1,11)
real(8) :: flux_top(1),diag_tr(1),rootsink(1,11,4),tmci(1),tmcf(1)
real(8) :: dr_ns(1,4),mask_soiltile(1,4),free_drain_coef(1,4),check_tr_ns(1,4),dr_corrnum_ns(1,4),d0
logical :: resolv(1)=.true.
read(*,*) n,njsc
read(*,*) dz
read(*,*) kfact_root(1,:,ins)
read(*,*) a_lin
read(*,*) b_lin
read(*,*) d_lin
read(*,*) k_lin
free_drain_coef=un
mask_soiltile=un
do j=1,n
 read(*,*) mcr(njsc(1)),mcs,flux_top
 read(*,*) mc(1,:,ins),profil_froz_hydro_ns(1,:,ins),rootsink(1,:,ins)
{src(5899, 5900)}
{src(5906, 5907)}
{src(5912, 5913)}
{src(5924, 5929)}
{src(8254, 8257)}
{src(8271, 8280)}
 hist(jsl)=i
{src(8282, 8283)}
{src(5933, 5934)}
{src(5939, 5939)}
{src(5941, 5942)}
 liquid=mcl(1,:,ins)
{src(8506, 8566)}
{src(5959, 5987)}
{src(8169, 8196)}
{src(6010, 6033)}
 d0=dr_ns(1,jst)
{src(6041, 6048)}
 write(*,'(88(ES26.17E3,1X))') real(hist,8),liquid,e,f,g1,rhs,mcl(1,:,ins),a(1,11),b(1,11),k(1,11), &
    tmci,tmcf,d0,check_tr_ns(1,jst),dr_corrnum_ns(1,jst),dr_ns(1,jst), &
    tmcf(1)-(tmci(1)-flux_top(1)-dr_ns(1,jst)-diag_tr(1)),(a(1,11)*mcl(1,11,jst)+b(1,11))/48d0
enddo
end program replay_soil
"""


def snow(root):
    src = extract(root, "explicitsnow.f90", SNOW)
    return f"""program replay_thin
implicit none
integer,parameter :: kjpindex=1,nsnow=3
integer :: ji,jj,j,n
real(8),parameter :: min_sechiba=1d-8,un=1d0,dt_sechiba=1800d0,tp_00=273.15d0
real(8) :: snowgone_delta(1),thrufal(1),snowmelt(1),totsnowheat(1),snowheat(1,3),snowdz(1,3),snowliq(1,3)
real(8) :: pgflux(1),soilflxresid(1),grndflux(1),snowrho(1,3),snowtemp(1,3),before
read(*,*) n
do j=1,n
 read(*,*) snowdz,snowliq,snowrho,snowtemp,snowheat,pgflux,soilflxresid,grndflux
 before=sum(snowrho*snowdz)
{src(1330, 1364)}
 write(*,'(15(ES26.17E3,1X))') snowdz,snowliq,snowrho,snowtemp,grndflux,snowmelt,sum(snowrho*snowdz)-before+snowmelt(1)
enddo
end program replay_thin
"""


def write(root, output):
    output.mkdir()
    for name, body in (("soil", hydrol(root)), ("thin", snow(root))):
        with (output / (name + ".f90")).open("xb") as stream:
            stream.write(body.encode("ascii"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write(args.root, args.output)
