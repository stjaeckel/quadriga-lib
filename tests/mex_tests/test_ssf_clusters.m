% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_ssf_clusters
% MEX interface test for quadriga_lib.ssf_clusters.
% Scope: argument and output handling, optional inputs, slot layout, error paths.
% Physics validation lives in the Catch2 suite (test_ssf_clusters.cpp, test_ssf_clusters_mf.cpp,
% test_ssf_clusters_quadriga.cpp).

%% Setup: UMi LOS and NLOS files, 4 links, LSPs and random values of the library
conf_dir = fullfile( fileparts( mfilename('fullpath') ), '..', '..', 'data', 'config' );
sp = quadriga_lib.conf_file_read( fullfile( conf_dir, '3GPP_38.901_v19_UMi_LOS.conf' ) );
sn = quadriga_lib.conf_file_read( fullfile( conf_dir, '3GPP_38.901_v19_UMi_NLOS.conf' ) );
tx_pos = [ 0; 0; 10 ];
rx_pos = [ 60, 10, 1.5; -30, 80, 1.5; 120, -40, 7.5; 15, 25, 1.5 ]';
[ lsp, rnd, rnd_f ] = draw( sp, 6e9, tx_pos, rx_pos, 11 );
[ lsp_n, rnd_n, rnd_fn, abs_toa_n, eod_n ] = draw( sn, 6e9, tx_pos, rx_pos, 12 );
N = sp.NumClusters - 1;                                                       % 12 LOS, 19 NLOS

% LOS geometry of slot 1
v = ( rx_pos - tx_pos )';                                                   % [n_link, 3]
aod_l = atan2( v(:, 2), v(:, 1) );
eod_l = atan2( v(:, 3), hypot( v(:, 1), v(:, 2) ) );
aoa_l = mod( aod_l + 2 * pi, 2 * pi ) - pi;                                   % aod + pi, wrapped

%% Basic call, all outputs
[ delay, power, aod, eod, aoa, eoa, n_active ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, ...
    '38.901', rnd_f );
assertEqual( size(delay), [4, N + 1] );
assertEqual( size(power), [4, N + 1] );
assertEqual( size(aod), [4, N + 1] );
assertEqual( size(eoa), [4, N + 1] );
assertEqual( size(n_active), [4, 1] );
assertTrue( isa(delay, 'double') && isa(power, 'double') && isa(eod, 'double') && isa(aoa, 'double') );
assertTrue( isa(n_active, 'uint32') );
assertEqual( delay(:, 1), zeros(4, 1) );
assertElementsAlmostEqual( aod(:, 1), aod_l, 'absolute', 1e-14 );
assertElementsAlmostEqual( eod(:, 1), eod_l, 'absolute', 1e-14 );
assertElementsAlmostEqual( aoa(:, 1), aoa_l, 'absolute', 1e-14 );
assertElementsAlmostEqual( eoa(:, 1), -eod_l, 'absolute', 1e-14 );
K = lsp(:, 1, 2);
assertElementsAlmostEqual( power(:, 1), K ./ (K + 1), 'absolute', 1e-14 );     % LOS slot
assertTrue( all( sum(power, 2) <= 1 + 1e-12 ) );                              % -25 dB removal, no renormalisation
assertEqual( n_active, uint32( sum( power(:, 2:end) > 0, 2 ) ) );
assertTrue( all( abs( aod(:) ) <= pi & abs( eod(:) ) <= pi / 2 ) );

% NLOS scenario: zero LOS power, the NLOS powers sum to 1
[ ~, pn ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn );
assertEqual( size(pn), [4, 20] );
assertEqual( pn(:, 1), zeros(4, 1) );
assertTrue( all( sum(pn, 2) <= 1 + 1e-12 & sum(pn, 2) > 0.9 ) );

%% Optional inputs: method
[ d2, p2 ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, [], rnd_f );
assertEqual( d2, delay );
assertEqual( p2, power );
[ dq, pq, ~, ~, ~, ~, nq ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga' );
assertEqual( size(dq), [4, N + 1] );
assertElementsAlmostEqual( sum(pq, 2), ones(4, 1), 'absolute', 1e-12 );      % no removal in 'quadriga'
assertEqual( nq, uint32( N * ones(4, 1) ) );
assertTrue( max(abs(dq(:) - delay(:))) > 1e-9 );

% '38.901_MF' with two frequencies and anchor LSPs: delays and angles per frequency
[ lsp2, ~, rnd_f1 ] = draw( sp, [ 6e9, 30e9 ], tx_pos, rx_pos, 11 );
rnd_f2 = quadriga_lib.gbsm_draw( sp, 'clsf', quadriga_lib.gbsm_init( sp, 'clsf', [], 2, 11 ), tx_pos, rx_pos, [], 2 );
lsp_a = draw( sp, 2e9, tx_pos, rx_pos, 11 );
[ dm, pm, am ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp2, rnd, '38.901_MF', cat( 3, rnd_f1, rnd_f2 ), lsp_a );
assertEqual( size(dm), [4, N + 1, 2] );
assertEqual( size(pm), [4, N + 1, 2] );
assertEqual( size(am), [4, N + 1, 2] );
assertEqual( rnd_f1, rnd_f );

%% Optional inputs: eod_offset_deg (NLOS, 38.901) and abs_toa (NLOS)
[ d0, ~, ~, e0 ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn );
[ ~, ~, ~, e1 ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn, [], eod_n );
[ ~, ~, ~, e2 ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn, [], [] );
assertEqual( e2, e0 );
assertTrue( max(max(abs(e1(:, 2:end) - e0(:, 2:end)))) > 1e-3 );
assertEqual( e1(:, 1), e0(:, 1) );                                            % LOS slot unchanged
[ dt, pt ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn, [], [], abs_toa_n );
assertTrue( all( abs_toa_n > 0 ) );
assertElementsAlmostEqual( dt(:, 2:end) - d0(:, 2:end), repmat( abs_toa_n, 1, 19 ), 'absolute', 1e-15 );
assertEqual( pt, pn );
assertEqual( quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn, [], [], abs_toa_n' ), dt );
dqn = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, 'quadriga', [], [], [], abs_toa_n );
assertEqual( min( dqn(:, 2:end), [], 2 ), abs_toa_n );                         % 'quadriga': first NLOS cluster at abs_toa
assert_throws( @() quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, 'quadriga' ), ...
    'Method ''quadriga'' requires ''abs_toa''' );                                                    % C++

%% Optional inputs: ground reflection (slot 2)
sg = sp;
sg.GR_enabled = 1;
gr = [ 5; 10; 15; 20 ] - 1j * [ 0.5; 1; 0; 2 ];
[ dg, pg, ag, eg, ~, eag ] = quadriga_lib.ssf_clusters( sg, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f, [], [], ...
    [], gr );
assertEqual( size(dg), [4, N + 2] );
assertEqual( pg(:, [1, 3:end]), power );                                      % other slots unchanged
assertTrue( all( pg(:, 2) > 0 ) );
assertElementsAlmostEqual( ag(:, 2), aod_l, 'absolute', 1e-14 );
e_gr = -atan2( tx_pos(3) + rx_pos(3, :)', hypot( v(:, 1), v(:, 2) ) );
assertElementsAlmostEqual( [ eg(:, 2), eag(:, 2) ], [ e_gr, e_gr ], 'absolute', 1e-14 );
d_gr = sqrt( sum( v(:, 1:2).^2, 2 ) + ( tx_pos(3) + rx_pos(3, :)' ).^2 );
assertElementsAlmostEqual( dg(:, 2), ( d_gr - sqrt( sum( v.^2, 2 ) ) ) / 299792458, 'absolute', 1e-15 );
[ ~, pg2 ] = quadriga_lib.ssf_clusters( sg, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f, [], [], [], gr - 1j );
assertTrue( max(abs(pg2(:, 2) - pg(:, 2))) > 1e-6 );                          % imaginary part reaches C++

%% Optional inputs: o2i (38.901, NLOS)
[ ~, ~, ~, ~, ~, eo ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn, [], [], ...
    [], [], [ false; true; false; false ] );
[ ~, ~, ~, ~, ~, ea ] = quadriga_lib.ssf_clusters( sn, tx_pos, rx_pos, lsp_n, rnd_n, '38.901', rnd_fn );
assertEqual( eo([1, 3, 4], :), ea([1, 3, 4], :) );
assertTrue( max(abs(eo(2, 2:end) - ea(2, 2:end))) > 1e-3 );
eo2 = ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, int32([ 0, 2, 0, 0 ]) );                % numeric, row
assertEqual( eo2, eo );
for cls = { 'uint8', 'int8', 'int16', 'single' }                              % any real class
    assertEqual( ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, cast( [ 0; 1; 0; 0 ], cls{1} ) ), eo );
end
assert_throws( @() ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, { 0; 1; 0; 0 } ), ...
    'Input ''o2i'' has an unsupported data type.' );
assert_throws( @() ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, [ 0; NaN; 0; 0 ] ), ...
    'Entries in ''o2i'' must be logical values, not NaN.' );
assert_throws( @() ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, single( [ 0; NaN; 0; 0 ] ) ), ...
    'Entries in ''o2i'' must be logical values, not NaN.' );
assertEqual( ssf_eoa( sn, tx_pos, rx_pos, lsp_n, rnd_n, rnd_fn, [] ), ea );

%% Optional inputs: n_cluster (counts, no index shift)
nc = [ 12; 6; 9; 12 ];
[ dc, pc, ac, ~, ~, ~, nac ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], ...
    [], [], [], nc );
assertEqual( pc(2, 8:end), zeros(1, 6) );                                     % slots 8 ... 13 inactive
assertEqual( dc(2, 8:end), zeros(1, 6) );
assertElementsAlmostEqual( ac(2, 8:end), repmat( aod_l(2), 1, 6 ), 'absolute', 1e-14 );
assertEqual( pc(3, 11:end), zeros(1, 3) );
assertEqual( nac, uint32(nc) );
assertEqual( quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    uint32(nc') ), dc );
assertEqual( quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    [] ), dq );

%% Outputs: none, and fewer than the maximum
quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f );
assertEqual( quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f ), delay );
[ ~, ~, ~, ~, aoa3 ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f );
assertEqual( aoa3, aoa );

%% NumClusters = 1: LOS path only
s1 = sp;
s1.NumClusters = 1;
s1.NumClusters_min = 1;
[ d1, p1, ~, ~, ~, ~, n1 ] = quadriga_lib.ssf_clusters( s1, tx_pos, rx_pos, lsp, zeros(4, 0) );
assertEqual( size(d1), [4, 1] );
assertEqual( p1, ones(4, 1) );
assertEqual( n1, uint32( zeros(4, 1) ) );

%% Type handling
[ ds, ps ] = quadriga_lib.ssf_clusters( sp, single(tx_pos), single(rx_pos), lsp, rnd, '38.901', rnd_f );
assertElementsAlmostEqual( ds, delay, 'relative', 1e-12 );
assertElementsAlmostEqual( ps, power, 'relative', 1e-12 );

%% Errors
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    [], 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out8( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga' ), 'Wrong number of output arguments.' );
msg_nc = 'Entries in ''n_cluster'' must be integers from 0 to 4294967295.';
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    [ 12; 6.5; 9; 12 ] ), msg_nc );
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    [ 12; -6; 9; 12 ] ), msg_nc );
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], [], [], [], ...
    [ 12; 3; 9; 12 ] ), 'Entries of ''n_cluster'' must be in [6, 12].' );                     % C++
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd ), ...
    'Input ''rnd_freq'' is required for method ''38.901''.' );                                       % C++
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'other' ), ...
    'Input ''method'' must be ''38.901'', ''38.901_MF'', ''38.901_LB'', ''38.901_MF_LB'' or ''quadriga''.' );                         % C++
assert_throws( @() quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp2, rnd, '38.901', rnd_f ), ...
    'Input ''lsp'' must have one frequency (n_freq = 1)' );                                              % C++
assert_throws( @() quadriga_lib.ssf_clusters( sg, tx_pos, rx_pos, lsp, rnd, 'quadriga' ), ...
    'Input ''gr_eps'' is required when ''GR_enabled'' is set.' );                                   % C++
[ d0, p0, ~, ~, ~, ~, n0 ] = quadriga_lib.ssf_clusters( sp, tx_pos, [], lsp(1:0, :, :), rnd(1:0, :), ...
    'quadriga' );                                                                                   % zero links
assertEqual( quadriga_lib.ssf_clusters( sp, tx_pos, zeros(3, 0), lsp(1:0, :, :), rnd(1:0, :), 'quadriga' ), d0 );
assertEqual( size(d0), [ 0, size(delay, 2) ] );
assertEqual( size(p0), [ 0, size(delay, 2) ] );
assertTrue( isempty(n0) && isa(n0, 'uint32') );

%% Links: an empty optional input of any shape selects the default (scenario without absolute TOA)
l3 = 1 : 3;
c_ref = cell(2, 7);
c_emp = cell(2, 7);
[ c_ref{1, :} ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos(:, l3), lsp(l3, :, :), rnd(l3, :), '38.901', ...
    rnd_f(l3, :) );
[ c_emp{1, :} ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos(:, l3), lsp(l3, :, :), rnd(l3, :), '38.901', ...
    rnd_f(l3, :), [], [], zeros(0, 1) );
[ c_ref{2, :} ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos(:, l3), lsp(l3, :, :), rnd(l3, :), 'quadriga' );
[ c_emp{2, :} ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos(:, l3), lsp(l3, :, :), rnd(l3, :), 'quadriga', ...
    zeros(0, 1), zeros(0, 1, 8), zeros(0, 1), zeros(0, 1), zeros(0, 1), false(0, 1), zeros(0, 1) );
assertEqual( size( c_emp{1, 1} ), [ 3, N + 1 ] );
assertEqual( c_emp, c_ref );

%% Zero links: all methods, LOS with ground reflection and NLOS; empty inputs of the right shape count as given
fc = [ 6e9; 30e9 ];
r0 = [];
for s = { sg, sn }
    sc = s{1};
    G = double( sc.GR_enabled > 0 );
    N0 = sc.NumClusters - 1;
    phase = quadriga_lib.gbsm_init( sc, 'lsf', [], 0, 13 );
    [ l0, at0, gre0, eo0, mu0, sig0 ] = quadriga_lib.lsp_generate( sc, fc, tx_pos, r0, ...
        quadriga_lib.gbsm_draw( sc, 'lsf', phase, tx_pos, r0 ) );
    rn0 = quadriga_lib.gbsm_draw( sc, 'cluster', quadriga_lib.gbsm_init( sc, 'cluster', [], 0, 13 ) , tx_pos, r0 );
    rf0 = zeros(0, N0, 2);
    rr0 = zeros(0, 14 * N0 * sc.NumSubPaths + N0, 2);
    for k = 1 : 2
        rf0(:, :, k) = quadriga_lib.gbsm_draw( sc, 'clsf', ...
            quadriga_lib.gbsm_init( sc, 'clsf', [], k, 13 ), tx_pos, r0, [], k );
        rr0(:, :, k) = quadriga_lib.gbsm_draw( sc, 'ray', quadriga_lib.gbsm_init( sc, 'ray', [], k, 13 ), ...
            tx_pos, r0, [], k, [], [], [], fc );
    end
    rq0 = quadriga_lib.gbsm_draw( sc, 'ray', quadriga_lib.gbsm_init( sc, 'ray', [], 0, 13 ), tx_pos, r0, [], 0, [], [], ...
        [], fc );
    assertEqual( [ size(l0), size(at0), size(gre0), size(eo0), size(rf0), size(rq0) ], ...
        [ 0, 2, 8, 0, 1, 0, 2, 0, 2, 0, N0, 2, 0, size(rq0, 2) ] );
    la0 = quadriga_lib.lsp_generate( sc, 2e9, tx_pos, r0, quadriga_lib.gbsm_draw( sc, 'lsf', phase, tx_pos, r0 ) );
    clu = cell(3, 7);
    [ clu{1, :} ] = quadriga_lib.ssf_clusters( sc, tx_pos, r0, l0(:, 1, :), rn0, '38.901', rf0(:, :, 1), [], ...
        eo0(:, 1), at0, gre0(:, 1), false(0, 1), zeros(0, 1) );
    [ clu{2, :} ] = quadriga_lib.ssf_clusters( sc, tx_pos, r0, l0, rn0, '38.901_MF', rf0, la0, [], at0, gre0 );
    [ clu{3, :} ] = quadriga_lib.ssf_clusters( sc, tx_pos, r0, l0, rn0, 'quadriga', [], [], eo0, at0, gre0 );
    n_slot = N0 + 1 + G;
    for m = 1 : 3
        n_fd = 1 + (m == 2);                                                  % '38.901_MF': delays per frequency
        for o = [ 1, 3, 4, 5, 6 ]
            assertEqual( size( clu{m, o}, 1 ), 0 );
            assertEqual( [ size( clu{m, o}, 2 ), size( clu{m, o}, 3 ) ], [ n_slot, n_fd ] );
        end
        assertEqual( [ size( clu{m, 2}, 1 ), size( clu{m, 2}, 2 ), size( clu{m, 2}, 3 ) ], [ 0, n_slot, 1 + (m > 1) ] );
        assertTrue( isa( clu{m, 7}, 'uint32' ) && isempty( clu{m, 7} ) );
    end
    % The rays of the zero-link clusters: a 1 x 0 struct array with all fields
    rays = cell(1, 3);
    rays{1} = quadriga_lib.ssf_rays( sc, tx_pos, r0, fc(1), l0(:, 1, :), mu0(:, 1, :), sig0(:, 1, :), clu{1, 1:6}, ...
        rr0(:, :, 1), [], '38.901', [], gre0(:, 1) );
    rays{2} = quadriga_lib.ssf_rays( sc, tx_pos, r0, fc, l0, mu0, sig0, clu{2, 1:6}, rr0, [], '38.901_MF', 2, gre0 );
    rays{3} = quadriga_lib.ssf_rays( sc, tx_pos, r0, fc, l0, mu0, sig0, clu{3, 1:6}, rq0, [], 'quadriga', [], gre0 );
    for m = 1 : 3
        assertTrue( isstruct( rays{m} ) );
        assertEqual( size( rays{m} ), [1, 0] );
        assertEqual( numel( fieldnames( rays{m} ) ), 19 );
    end
end

end

% LSPs and the random values of one scenario at the links
function [ lsp, rnd, rnd_f, abs_toa, eod_offset_deg ] = draw( sp, fc, tx_pos, rx_pos, seed )
phase = quadriga_lib.gbsm_init( sp, 'lsf', [], 0, seed );
[ lsp, abs_toa, ~, eod_offset_deg ] = quadriga_lib.lsp_generate( sp, fc, tx_pos, rx_pos, ...
    quadriga_lib.gbsm_draw( sp, 'lsf', phase, tx_pos, rx_pos ) );
rnd = quadriga_lib.gbsm_draw( sp, 'cluster', quadriga_lib.gbsm_init( sp, 'cluster', [], 0, seed ) , tx_pos, rx_pos );
rnd_f = quadriga_lib.gbsm_draw( sp, 'clsf', quadriga_lib.gbsm_init( sp, 'clsf', [], 1, seed ), tx_pos, rx_pos, [], 1 );
end

% EoA of the '38.901' method with an O2I flag
function eoa = ssf_eoa( sp, tx_pos, rx_pos, lsp, rnd, rnd_f, o2i )
[ ~, ~, ~, ~, ~, eoa ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, '38.901', rnd_f, [], [], [], ...
    [], o2i );
end

% Request 8 outputs so that the output-count guard fires
function out8(varargin)
[~, ~, ~, ~, ~, ~, ~, ~] = quadriga_lib.ssf_clusters( varargin{:} ); %#ok<ASGLU>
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
