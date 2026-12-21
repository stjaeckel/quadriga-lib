% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_ssf_rays
% MEX interface test for quadriga_lib.ssf_rays.
% Scope: argument and output handling, ray struct fields, index conversion, error paths.
% Physics validation lives in the Catch2 suite (test_ssf_rays.cpp, test_ssf_rays_quadriga.cpp).

%% Setup: UMi LOS with ground reflection, 3 links, two frequencies
conf_dir = fullfile( fileparts( mfilename('fullpath') ), '..', '..', 'data', 'config' );
sp = quadriga_lib.conf_file_read( fullfile( conf_dir, '3GPP_38.901_v19_UMi_LOS.conf' ) );
sp.GR_enabled = 1;
tx_pos = [ 0; 0; 10 ];
rx_pos = [ 60, 10, 1.5; -30, 80, 1.5; 120, -40, 7.5 ]';
fc = [ 6e9; 30e9 ];
[ lsp, mu, sig, gr ] = lsps( sp, fc, tx_pos, rx_pos );
rnd = quadriga_lib.gbsm_draw( sp, 'cluster', quadriga_lib.gbsm_init( sp, 'cluster', [], 0, 7 ) , tx_pos, rx_pos );
N = sp.NumClusters - 1;
M = sp.NumSubPaths;
n_ray = 2 + N * M;                                                            % LOS, GR, N clusters of M rays
fields = { 'method', 'tx_pos', 'rx_pos', 'center_freq', 'delay', 'power', 'aod', 'eod', 'aoa', 'eoa', ...
    'polmat', 'path_type', 'tap', 'gr_eps', 'fbs_pos', 'lbs_pos', 'fallback', 'vis_region', 'nf_scale' };

% 'quadriga': clusters of all frequencies, the shared "ray" set
[ d, p, aod, eod, aoa, eoa ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], ...
    [], gr );
rq = quadriga_lib.gbsm_draw( sp, 'ray', quadriga_lib.gbsm_init( sp, 'ray', [], 0, 7 ), tx_pos, rx_pos, [], 0, [], ...
    [], [], fc );

% '38.901_MF': per-frequency cluster and "ray" sets, anchor LSPs at 2 GHz
rf = cat( 3, cset( sp, 'cluster', 1, tx_pos, rx_pos, fc ), cset( sp, 'cluster', 2, tx_pos, rx_pos, fc ) );
rr = cat( 3, cset( sp, 'ray', 1, tx_pos, rx_pos, fc ), cset( sp, 'ray', 2, tx_pos, rx_pos, fc ) );
la = lsps( sp, 2e9, tx_pos, rx_pos );
[ dm, pm, aodm, eodm, aoam, eoam ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901_MF', rf, la, ...
    [], [], gr );
[ dl, pl ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901_MF_LB', rf, la, [], [], gr );   % as '38.901_MF'
assertEqual( dl, dm );
assertEqual( pl, pm );
mf = @( fl, varargin ) quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, dm, pm, aodm, eodm, aoam, eoam, ...
    rr, fl, '38.901_MF', varargin{:} );

%% Basic call and values: all fields, sizes and classes ('quadriga')
rays = quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, [], 'quadriga', ...
    [], gr );
assertEqual( size(rays), [1, 3] );
assertEqual( fieldnames(rays)', fields );
for l = 1 : 3
    r = rays(l);
    assertEqual( r.method, 'quadriga' );
    assertEqual( r.tx_pos, tx_pos );
    assertEqual( r.rx_pos, rx_pos(:, l) );
    assertEqual( r.center_freq, fc );
    assertEqual( size(r.delay), [n_ray, 1] );
    assertEqual( size(r.power), [n_ray, 2] );
    assertEqual( size(r.eoa), [n_ray, 1] );
    assertEqual( size(r.polmat), [8, n_ray, 2] );
    assertTrue( isa(r.path_type, 'uint32') && isa(r.tap, 'uint32') && isa(r.fallback, 'uint32') );
    assertEqual( r.path_type(1:3), uint32( [0; 1; 2] ) );                     % codes, not shifted
    assertEqual( r.tap(1:3), uint32( [0; 3; 6] ) );
    assertEqual( r.gr_eps, gr(l, :).' );
    assertTrue( isempty(r.fbs_pos) && isempty(r.lbs_pos) && isempty(r.fallback) );
    assertElementsAlmostEqual( r.power(1, :), reshape( p(l, 1, :), 1, [] ), 'absolute', 1e-14 );
end

% Ground reflection disabled: no GR ray, empty permittivity fields
sn = sp;
sn.GR_enabled = 0;
[ d0, p0, a0, e0, b0, f0 ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp, rnd, 'quadriga' );
r0 = quadriga_lib.ssf_rays( sn, tx_pos, rx_pos, fc, lsp, mu, sig, d0, p0, a0, e0, b0, f0, rq, [], 'quadriga' );
assertEqual( size(r0(1).delay), [n_ray - 1, 1] );
assertEqual( fieldnames(r0)', fields );
assertTrue( isempty(r0(1).gr_eps) );
assertEqual( r0(1).tap(1:2), uint32( [0; 3] ) );

% Links: empty permittivities select the default (unused without, missing with ground reflection)
re = quadriga_lib.ssf_rays( sn, tx_pos, rx_pos, fc, lsp, mu, sig, d0, p0, a0, e0, b0, f0, rq, [], 'quadriga', [], ...
    zeros(0, 2) );
assertEqual( re, r0 );
assert_throws( @() quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, ...
    [], 'quadriga', [], zeros(0, 2) ), 'is required when ''GR_enabled'' is set.' );

%% Optional inputs: flags (omitted, [] or {} = none), method, i_freq (1-based)
r2 = mf( [], 1, gr );
assertEqual( r2(1).center_freq, fc(1) );
r3 = mf( [], 2, gr );
assertEqual( r3(1).center_freq, fc(2) );                                 % rays(1).center_freq == fc(i_freq)
assertEqual( r3(2).gr_eps, gr(2, 2) );
assertEqual( size(r3(1).power), [n_ray, 1] );
assertTrue( max(abs(r3(1).delay - r2(1).delay)) > 0 );
r4 = mf( [], int32(2), gr );                                    % integer class for the index
assertEqual( r4(1).delay, r3(1).delay );
assertEqual( r4(1).method, '38.901_MF' );
rt = mf( {}, 1, gr );
assertEqual( rt(3).polmat, r2(3).polmat );
assertTrue( max(max(abs(r2(3).polmat(2 : 2 : 8, 3 : end)))) > 0.1 );                % default: random initial phases
rt = mf( 'polvar', 1, gr );
assertTrue( max(abs(rt(3).polmat(:) - r2(3).polmat(:))) > 1e-6 );
assertEqual( rt(3).delay, r2(3).delay );
rt = mf( 'nophase', 1, gr );
assertEqual( rt(3).polmat(2 : 2 : 8, 3 : end), zeros(4, n_ray - 2) );              % initial phases 0: real matrices
r5 = mf( [], [], gr );
assertEqual( r5(2).polmat, r2(2).polmat );
rl = quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, dm, pm, aodm, eodm, aoam, eoam, rr, [], ...
    '38.901_MF_LB', 2, gr );                                                % one tap per cluster, cluster powers kept
assertEqual( rl(1).method, '38.901_MF_LB' );
assertEqual( rl(1).tap(3:end), uint32( 3 * reshape( repmat( 1 + (1:N), M, 1 ), [], 1 ) ) );
assertElementsAlmostEqual( sum( reshape( rl(1).power(3:end), M, N ), 1 ), reshape( pm(1, 3:end, 2), 1, [] ), 'relative', 1e-12 );

% Default method '38.901' at one frequency; 'rnd_ray' as [n_link, n_gen]
[ d1, p1, a1, e1, b1, f1 ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp(:, 1, :), rnd, '38.901', ...
    rf(:, :, 1), [], [], [], gr(:, 1) );
rd = quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc(1), lsp(:, 1, :), mu(:, 1, :), sig(:, 1, :), d1, p1, a1, e1, ...
    b1, f1, rr(:, :, 1), [], [], [], gr(:, 1) );
assertEqual( rd(1).method, '38.901' );
assertEqual( rd(1).center_freq, fc(1) );

%% Outputs and type handling
quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, [], 'quadriga', ...
    [], gr );                                                                 % zero outputs
rs = quadriga_lib.ssf_rays( sp, single(tx_pos), rx_pos, fc', lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, ...
    [], 'quadriga', [], gr );
assertEqual( rs(2).delay, rays(2).delay );                                    % single 'tx_pos', row 'center_freq'

%% Visibility regions at the Tx (flag 'sns', TR 38.901 clause 7.6.14.1.3): the 'cluster' set
N = sp.NumClusters - 1;
phs = quadriga_lib.gbsm_init( sp, 'cluster', [], 0, 7 );
assertEqual( size( phs, 2 ), 14 * N + 5 );
rcs = quadriga_lib.gbsm_draw( sp, 'cluster', phs, tx_pos, rx_pos );
rv = quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, 'sns', 'quadriga', ...
    [], gr, rcs );
assertEqual( size( rv(1).vis_region ), [ 4, numel( rv(1).delay ), numel( fc ) ] );
assertTrue( isempty( rays(1).vis_region ) );

%% Near field (flag 'nearfield', TR 38.901 clause 7.6.13): nf_scale [n_ray, n_freq], LOS and GR 1
spn = sp;
spn.NF_k1 = 2; spn.NF_alpha = 1.53; spn.NF_beta = 1.42;
rn = quadriga_lib.ssf_rays( spn, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, 'nearfield', 'quadriga', ...
    [], gr, rcs );
assertEqual( size( rn(1).nf_scale ), [ numel( rn(1).delay ), numel( fc ) ] );
assertEqual( rn(1).nf_scale(1, :), ones( 1, numel( fc ) ) );
assertTrue( all( rn(1).nf_scale(:) >= 0 & rn(1).nf_scale(:) <= 1 ) && any( rn(1).nf_scale(:) < 1 ) );
assertTrue( isempty( rays(1).nf_scale ) );
assert_throws( @() quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq, 'sns', ...
    'quadriga', [], gr ), 'Input ''rnd_cluster'' must have size' );

%% Errors
args = { sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rq };
assert_throws( @() quadriga_lib.ssf_rays( args{1:13} ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.ssf_rays( args{:}, [], 'quadriga', 1, gr, [], 1 ), ...
    'Wrong number of input arguments.' );
assert_throws( @() out2( args{:}, [], 'quadriga', 1, gr ), 'Wrong number of output arguments.' );
assert_throws( @() mf( [], 0, gr ), 'Input ''i_freq'' cannot be 0 (1-based index).' );
assert_throws( @() mf( [], 3, gr ), 'Input ''i_freq'' is out of range for 2 frequencies.' );
assert_throws( @() quadriga_lib.ssf_rays( args{1:4}, lsp(:, :, 1:7), args{6:end}, [], 'quadriga', [], gr ), ...
    'Input ''lsp'' must have size [n_link, n_freq, 8].' );
assert_throws( @() quadriga_lib.ssf_rays( args{:}, [], 'quadriga' ), 'is required when ''GR_enabled'' is set.' );
assert_throws( @() quadriga_lib.ssf_rays( args{:}, [], 'foo' ), 'Input ''method'' must be' );
assert_throws( @() quadriga_lib.ssf_rays( args{:}, 'polvar', 'quadriga', [], gr ), ...
    'Flag ''polvar'' applies to the TR methods only.' );
assert_throws( @() quadriga_lib.ssf_rays( args{:}, 'random', 'quadriga', [], gr ), ...
    'Input ''flags'' has the unknown flag ''random''; allowed: ''nophase'', ''polvar'', ''sns'', ''nearfield''.' );

end

% LSPs, means, std and ground permittivity at the links
function [ lsp, mu, sig, gr ] = lsps( sp, fc, tx_pos, rx_pos )
phase = quadriga_lib.gbsm_init( sp, 'lsf', [], 0, 7 );
[ lsp, ~, gr, ~, mu, sig ] = quadriga_lib.lsp_generate( sp, fc, tx_pos, rx_pos, ...
    quadriga_lib.gbsm_draw( sp, 'lsf', phase, tx_pos, rx_pos ) );
end

% Per-frequency random set k (1-based frequency index); the per-frequency cluster set is 'clsf'
function rnd = cset( sp, set_type, k, tx_pos, rx_pos, fc )
if strcmp( set_type, 'cluster' )
    set_type = 'clsf';
end
rnd = quadriga_lib.gbsm_draw( sp, set_type, quadriga_lib.gbsm_init( sp, set_type, [], k, 7 ), tx_pos, rx_pos, [], k, ...
    [], [], [], fc );
end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.ssf_rays( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
