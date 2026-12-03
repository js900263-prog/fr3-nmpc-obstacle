"""수학·파라미터·실제 IPOPT 연결 검증. 로봇 충돌회피 성공 검증은 아닙니다.
실행: python -m unittest test_math_and_solver -v (MuJoCo 불필요)
"""
import unittest
import numpy as np
import casadi as ca
from config import *
from distance_only import point_risk_ca,arm_cost_ca,arm_diagnostics_np,static_preference_ca
from obstacle_motion import DynamicObstacleModel
from nmpcc import DualMirrorCoopForceObsNMPCC

def synthetic_parameters(N):
    """실제 Panda 모델이 아닌 P 슬롯/최적화 연결 검사용 합성 모델."""
    q=Q_HOME_LEFT.copy()
    prm=dict(x_current=np.r_[q,np.zeros(7),q,np.zeros(7)],qL_lin=q,qR_lin=q,
        rL_ref=np.array([0.,-.25,.5]),rR_ref=np.array([0.,.25,.5]),
        rL_env=np.array([0.,-.25,.5]),rR_env=np.array([0.,.25,.5]),
        fL_ref=np.zeros(3),fR_ref=np.zeros(3),
        p_obs_horizon=np.tile(np.array([2.,0.,.5])[:,None],(1,N+1)),
        v_obs_horizon=np.zeros((3,N+1)),d_RL_ref=np.array([0.,.5,0.]),
        d_LR_ref=np.array([0.,-.5,0.]),eta_cop=.35,eta_f=0.,obs_weight=OBS_WEIGHT,
        tau_prev=np.zeros(14),fL_prev=np.zeros(3),fR_prev=np.zeros(3),
        ML=np.eye(7),MR=np.eye(7),biasL=np.zeros(7),biasR=np.zeros(7))
    jac=np.zeros((3,7));jac[:,:3]=.1*np.eye(3)
    for arm in ['L','R']:
        for point in ['4','6','h']:
            prm['p'+arm+point]=prm['r'+arm+'_ref'].copy();prm['J'+arm+point]=jac.copy()
    return prm

class MathTests(unittest.TestCase):
    def test_approach_recede_and_already_inside(self):
        p=np.zeros(3);po=np.array([.17,0.,0.]);v=np.zeros(3)
        a=np.array(point_risk_ca(p,v,po,[-.2,0.,0.])).reshape(-1)
        r=np.array(point_risk_ca(p,v,po,[.2,0.,0.])).reshape(-1)
        # TTC 식은 (현재 거리-D_SAFE)/접근속도이므로 config 변경에도 유효해야 한다.
        expected_ttc=(.17-D_SAFE)/.2
        self.assertAlmostEqual(a[1],.2,places=6);self.assertAlmostEqual(a[2],expected_ttc,places=5)
        self.assertEqual(r[1],0.);self.assertEqual(r[5],0.)
        inside=np.array(point_risk_ca(p,v,[.03,0.,0.],v)).reshape(-1)
        self.assertEqual(inside[2],0.);self.assertEqual(inside[5],1.)
    def test_distance_only_and_bounds(self):
        ps=np.zeros((3,3));vs=np.zeros((3,3))
        a=arm_diagnostics_np(ps,vs,[.17,0.,0.],[-.2,0.,0.],0.,False)
        b=arm_diagnostics_np(ps,vs,[.17,0.,0.],[-.2,0.,0.],0.,True)
        self.assertAlmostEqual(a[6],float(static_preference_ca(0.)));self.assertGreater(b[6],a[6])
        self.assertLessEqual(b[6],D_PREF_MAX);self.assertEqual(W_PREF_FIXED,1.)
    def test_zero_risk_and_gradient_finite(self):
        ps=[np.zeros(3)]*3;vs=[np.zeros(3)]*3
        a,_=arm_cost_ca(ps,vs,[2,0,0],[0,0,0],0.,True)
        b,_=arm_cost_ca(ps,vs,[2,0,0],[0,0,0],0.,False)
        self.assertEqual(float(a),float(b))
        x=ca.SX.sym('x',6)
        cost,_=arm_cost_ca([x[:3]]*3,[x[3:]]*3,ca.DM.zeros(3),ca.DM.zeros(3),0.)
        fn=ca.Function('gradient',[x],[cost,ca.gradient(cost,x),ca.hessian(cost,x)[0]])
        for vec in [np.zeros(6),np.array([.17,0,0,.2,0,0])]:
            for value in fn(vec):self.assertTrue(np.isfinite(np.asarray(value)).all())
    def test_motion_prediction(self):
        model=DynamicObstacleModel(np.zeros(3),amplitude=np.array([0.,.3,0.]),omega=1.,mode='sinusoidal')
        p=model.predict(.2,.05,7)
        np.testing.assert_allclose(p.positions[:,1],.3*np.sin(p.times))
        np.testing.assert_allclose(p.velocities[:,1],.3*np.cos(p.times))

class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctrl=DualMirrorCoopForceObsNMPCC()
        cls.horizon_ctrl=DualMirrorCoopForceObsNMPCC(
            preference_mode='horizon',risk_weights=(M_DISTANCE,0.0,M_TTC))
    def test_active_avoidance_problem(self):
        c=self.ctrl
        # D_SAFE/D_PREF를 바꿔도 장애물 비용이 실제 활성화되는 범위에서 검사한다.
        near=max(D_SAFE+.01,min(D_PREF_MIN-.01,D_INFLUENCE-.03))
        medium=max(D_SAFE+.02,min(D_PREF_MIN-.002,D_INFLUENCE-.02))
        for distance,velocity in [(near,-.1),(medium,-.1),(near,-.05),(medium,-.05)]:
            with self.subTest(distance=distance,velocity=velocity):
                p=synthetic_parameters(c.N)
                p['p_obs_horizon']=np.tile([distance,-.25,.5],(c.N+1,1)).T
                p['p_obs_horizon'][0,:]+=velocity*c.dt*np.arange(c.N+1)
                p['v_obs_horizon'][0,:]=velocity
                c.last_solution=None
                tau,elapsed,status=c.solve(p)
                self.assertTrue(np.isfinite(tau).all())
                # Successful avoidance may make obstacle cost exactly zero.
                self.assertGreater(float(np.linalg.norm(tau)),1e-3)
                self.assertGreater(c.last_diagnostics[6,0],float(static_preference_ca(0.)))
                print(f'Active synthetic {distance}, {velocity}: {status}, {elapsed:.4f}s')

    def test_reject_unsuccessful_solver_output(self):
        c=self.ctrl;p=synthetic_parameters(c.N)
        x=c.make_guess(p['x_current'],p['biasL'],p['biasR'])
        f,g,_,_=c.evaluate(x,c.pack_parameters(p))
        real=c.solver
        class FailedSolver:
            def __call__(self,**kwargs):return {'x':ca.DM(x),'g':g,'f':f}
            def stats(self):return {'success':False,'return_status':'Maximum_Iterations_Exceeded'}
        try:
            c.solver=FailedSolver()
            with self.assertRaises(RuntimeError):c.solve(p)
            self.assertIsNone(c.last_solution)
        finally:c.solver=real

    def test_plot_log_schema(self):
        import tempfile
        from pathlib import Path
        from plots import plot_run
        c=self.ctrl;p=synthetic_parameters(c.N);c.solve(p)
        diag=c.last_diagnostics[:,0].reshape(2,8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sample.npz'
            np.savez_compressed(path,time=np.array([0.,.05]),
                diagnostics=np.array([diag,diag]),p_obs=np.zeros((2,3)),
                target_error=np.zeros((2,2)),solve_time=np.array([0.,.05]),
                solve_solve_time=np.array([.01,.02]),solve_success=np.array([True,True]),
                solve_horizon=np.array([c.last_diagnostics,c.last_diagnostics]),
                solve_costs=np.array([c.last_costs,c.last_costs]),
                cost_names=np.asarray(c.cost_names),d_safe=D_SAFE,d_pref_max=D_PREF_MAX,w_pref=W_PREF_FIXED)
            plot_run(path,tmp)
            self.assertEqual(len(list(Path(tmp).glob('*.png'))),3)

    def test_pack_size_order_and_validation(self):
        c=self.ctrl;p=synthetic_parameters(c.N);p['v_obs_horizon']=np.arange(24.).reshape(3,8)
        packed=c.pack_parameters(p);self.assertEqual(len(packed),c.P_DIM)
        np.testing.assert_array_equal(packed[84:108],p['v_obs_horizon'].reshape(-1,order='F'))
        p['v_obs_horizon']=np.zeros((8,3))
        with self.assertRaises(ValueError):c.pack_parameters(p)
    def test_risk_input_and_future_position_semantics(self):
        c=self.ctrl;p=synthetic_parameters(c.N)
        active_distance=float(static_preference_ca(0.0))-.01
        p['p_obs_horizon']=np.tile([active_distance,-.25,.5],(c.N+1,1)).T
        z=c.make_guess(p['x_current'],p['biasL'],p['biasR'])
        _,_,d0,c0=c.evaluate(z,c.pack_parameters(p))
        # Future velocity affects diagnostics, not frozen preference/objective.
        p['v_obs_horizon'][0,-1]=-.2
        _,_,d1,c1=c.evaluate(z,c.pack_parameters(p))
        np.testing.assert_allclose(c0,c1)
        np.testing.assert_allclose(d0[6,:],d1[6,:])
        self.assertLess(float(d1[2,-1]),float(d0[2,-1]))
        # Current measured velocity changes preference in every stage.
        p['v_obs_horizon'][0,0]=-.2
        _,_,d2,c2=c.evaluate(z,c.pack_parameters(p))
        self.assertGreater(float(d2[6,0]),float(d1[6,0]))
        self.assertAlmostEqual(float(d2[6,-1]),float(d2[6,0]))
        self.assertGreater(float(c2[c.cost_names.index('obstacle')]),float(c1[c.cost_names.index('obstacle')]))
        # Terminal obstacle position is still used, independently of current risk.
        p['p_obs_horizon'][0,-1]=max(D_SAFE+.005,active_distance-.03)
        _,_,d3,c3=c.evaluate(z,c.pack_parameters(p))
        self.assertGreater(float(c3[c.cost_names.index('terminal_obstacle')]),float(c2[c.cost_names.index('terminal_obstacle')]))

    def test_horizon_risk_recomputes_future_preference(self):
        c=self.horizon_ctrl;p=synthetic_parameters(c.N)
        active_distance=float(static_preference_ca(0.0))-.005
        p['p_obs_horizon']=np.tile([active_distance,-.25,.5],(c.N+1,1)).T
        z=c.make_guess(p['x_current'],p['biasL'],p['biasR'])
        _,_,d0,c0=c.evaluate(z,c.pack_parameters(p))
        p['v_obs_horizon'][0,-1]=-.3
        _,_,d1,c1=c.evaluate(z,c.pack_parameters(p))
        self.assertGreater(float(d1[6,-1]),float(d0[6,-1]))
        self.assertGreater(float(c1[c.cost_names.index('terminal_obstacle')]),
                           float(c0[c.cost_names.index('terminal_obstacle')]))

    def test_uncertainty_margin_grows_with_stage(self):
        c=DualMirrorCoopForceObsNMPCC(N=2,uncertainty_growth_mps=.02,
                                     preference_mode='horizon')
        self.assertGreater(c.combined_radii_at(2)[0],c.combined_radii_at(0)[0])

    def test_actual_ipopt_and_cost_accounting(self):
        c=self.ctrl;p=synthetic_parameters(c.N);tau,elapsed,status=c.solve(p)
        self.assertTrue(np.isfinite(tau).all());self.assertTrue(np.all(np.abs(tau)<=TAU_LIMIT+1e-6))
        obj,_,diag,costs=c.evaluate(c.last_solution,c.pack_parameters(p))
        self.assertAlmostEqual(float(obj),float(np.asarray(costs).sum()),places=8)
        self.assertEqual(np.shape(diag),(16,8));self.assertGreater(elapsed,0)

if __name__=='__main__':unittest.main(verbosity=2)
