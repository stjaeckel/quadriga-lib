% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_gbsm_channel
% MEX interface test for quadriga_lib.gbsm_channel.
% Scope: argument and output handling, optional inputs, index conversion, error paths.
% Physics validation lives in the Catch2 suite (test_gbsm_channel.cpp).

%% Setup: UMi LOS with ground reflection, 'quadriga' rays of one link at two frequencies, solved
conf_dir = fullfile( fileparts( mfilename('fullpath') ), '..', '..', 'data', 'config' );
sp = quadriga_lib.conf_file_read( fullfile( conf_dir, '3GPP_38.901_v19_UMi_LOS.conf' ) );
sp.GR_enabled = 1;
tx_pos = [ 0; 0; 10 ];
rx_pos = [ 60; 10; 1.5 ];
fc = [ 3.5e9; 28e9 ];
phase = quadriga_lib.gbsm_init( sp, 'lsf', [], 0, 9 );
[ lsp, ~, gre, ~, mu, sig ] = quadriga_lib.lsp_generate( sp, fc, tx_pos, rx_pos, ...
    quadriga_lib.gbsm_draw( sp, 'lsf', phase, tx_pos, rx_pos ) );
rnd = quadriga_lib.gbsm_draw( sp, 'cluster', quadriga_lib.gbsm_init( sp, 'cluster', [], 0, 9 ) , tx_pos, rx_pos );
[ d, p, aod, eod, aoa, eoa ] = quadriga_lib.ssf_clusters( sp, tx_pos, rx_pos, lsp, rnd, 'quadriga', [], [], [], ...
    [], gre );
rr = quadriga_lib.gbsm_draw( sp, 'ray', quadriga_lib.gbsm_init( sp, 'ray', [], 0, 9 ), tx_pos, rx_pos, [], 0, [], ...
    [], [], fc );
rays = quadriga_lib.ssf_rays( sp, tx_pos, rx_pos, fc, lsp, mu, sig, d, p, aod, eod, aoa, eoa, rr, [], 'quadriga', ...
    [], gre );
rays = quadriga_lib.ssf_scatterers( rays );
tx = quadriga_lib.generate_antenna( 'omni' );
rx = quadriga_lib.generate_antenna( 'xpol' );
taps = unique( rays.tap );
n_tap = numel( taps );
n_path = sum( any( rays.power > 0, 2 ) | rays.path_type < 2 );

%% Basic call and values ('drift', the default of 'quadriga'; 'taps'); optional inputs incl. ray_loss_dB below
[ chan, par ] = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90 );
assertEqual( size(chan), [1, 1] );
assertEqual( size(chan.coeff), [2, 1, n_tap] );
assertEqual( size(chan.delay), [2, 1, n_tap] );
assertEqual( chan.center_freq, fc(1) );
assertEqual( chan.tx_pos, tx_pos );
assertEqual( chan.rx_pos, rx_pos );
assertEqual( fieldnames(par)', { 'tap', 'path_type', 'cluster', 'n_ray_tap', 'fbs_pos', 'lbs_pos', 'gr_pos', 'link_gain_dB', 'b_med', ...
    'b_eff', 'limit', 'ratio', 'ratio_total' } );
assertTrue( isa(par.tap, 'uint32') && isa(par.n_ray_tap, 'uint32') );
assertEqual( par.tap, taps );                                                 % codes, not shifted
assertEqual( par.tap(1:2), uint32( [0; 3] ) );
assertEqual( par.cluster, idivide( par.tap, uint32( 3 ) ) );                  % the slot of ssf_rays
assertTrue( isa(par.path_type, 'uint32') );
assertEqual( par.path_type, uint32( [0; 1; 2 * ones(numel(taps) - 2, 1)] ) );   % LOS, GR, NLOS per tap
assertEqual( par.link_gain_dB, -90 );
assertEqual( par.ratio, [0; 0] );
assertEqual( size(par.fbs_pos), [3, n_path] );
kept = any( rays.power > 0, 2 ) | rays.path_type < 2;
assertEqual( par.fbs_pos, single( rays.fbs_pos(:, kept) ) );                 % float32 copies
assertEqual( par.lbs_pos, single( rays.lbs_pos(:, kept) ) );
assertTrue( isa(par.gr_pos, 'single') && isequal( size(par.gr_pos), [3, 1] ) );

%% Optional inputs: link_gain_dB (default 0 dB), flags, i_freq (1-based), positions, orientations, kf_ratio
[ c2, p2 ] = quadriga_lib.gbsm_channel( tx, rx, rays );
assertEqual( p2.link_gain_dB, 0 );
assertEqual( quadriga_lib.gbsm_channel( tx, rx, rays, [], [], [], [], [], [], [], [], [] ), c2 );   % [] = omitted
assertElementsAlmostEqual( c2.coeff * 10^(-90/20), chan.coeff, 'absolute', 1e-12 * max( abs( chan.coeff(:) ) ) );
[ c2, p2 ] = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90 );
assertEqual( c2.coeff, chan.coeff );
assertEqual( p2, par );
[ c2, p2 ] = quadriga_lib.gbsm_channel( tx, rx, rays, 'phase', [], -90 );
assertTrue( ~isfield( p2, 'fbs_pos' ) );
assertEqual( size(c2.coeff), size(chan.coeff) );
[ c3, p3 ] = quadriga_lib.gbsm_channel( tx, rx, rays, { 'rays', 'drift' }, [], -90 );
assertEqual( size(c3.coeff), [2, 1, n_path] );
assertEqual( size(c3.path_gain), [n_path, 1] );
assertEqual( size(c3.fbs_pos), [3, n_path] );
assertEqual( numel(p3.tap), n_path );
assertTrue( ~isfield( p3, 'n_ray_tap' ) );
c4 = quadriga_lib.gbsm_channel( tx, rx, rays, [], 2, -90 );
assertEqual( c4.center_freq, fc(2) );
assertTrue( max( abs( c4.coeff(:) - chan.coeff(:) ) ) > 1e-9 );
c6 = quadriga_lib.gbsm_channel( tx, rx, rays, [], 1, -90, tx_pos, [ rx_pos, rx_pos + [ 1; 0; 0 ] ] );
assertEqual( size(c6.coeff), [2, 1, n_tap, 2] );
assertEqual( c6.rx_pos, [ rx_pos, rx_pos + [ 1; 0; 0 ] ] );
assertElementsAlmostEqual( c6.coeff(:, :, :, 1), chan.coeff, 'absolute', 1e-12 );
[ c7, p7 ] = quadriga_lib.gbsm_channel( tx, rx, rays, [], 1, [ -90; -80 ], [], [ rx_pos, rx_pos + [ 1; 0; 0 ] ] );
assertEqual( p7.link_gain_dB, [ -90; -80 ] );
assertTrue( p7.ratio(2) > 0 && p7.ratio(1) == 0 );
c8 = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90, [], [], [ 0, 0, 1 ], [ 0, 0.5, 0 ] );
assertEqual( c8.tx_orientation, [ 0; 0; 1 ] );
assertEqual( c8.rx_orientation, [ 0; 0.5; 0 ] );
assertTrue( max( abs( c8.coeff(:) - chan.coeff(:) ) ) > 1e-9 );
c9 = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90, [], [], [], [], 0 );
assertTrue( max( abs( c9.coeff(:) - chan.coeff(:) ) ) > 1e-9 );        % kf_ratio 0
s = rays;
s.center_freq(2) = 60e9;                                                 % oxygen absorption needs > 52 GHz
c9 = quadriga_lib.gbsm_channel( tx, rx, s, 'rays', 2, -90 );
c0 = quadriga_lib.gbsm_channel( tx, rx, s, { 'rays', 'oxygen' }, 2, -90 );
assertTrue( all( c0.path_gain < c9.path_gain ) );
c9 = quadriga_lib.gbsm_channel( tx, rx, rays, 'absolute', [], -90 );
assertElementsAlmostEqual( c9.delay - chan.delay, norm( rx_pos - tx_pos ) / 299792458 * ones( 2, 1, n_tap ), ...
    'absolute', 1e-15 );                                                      % absolute
L = zeros( numel( rays.path_type ), 1 );
L(1) = 20;                                                               % ray_loss_dB on the LOS ray
c0 = quadriga_lib.gbsm_channel( tx, rx, rays, 'rays', [], -90 );
c9 = quadriga_lib.gbsm_channel( tx, rx, rays, 'rays', [], -90, [], [], [], [], [], L );
assertElementsAlmostEqual( c9.coeff(:, :, 1), 0.1 * c0.coeff(:, :, 1), 'absolute', 1e-12 * max( abs( c0.coeff(:) ) ) );
assertEqual( c9.coeff(:, :, 2:end), c0.coeff(:, :, 2:end) );

%% Outputs: 0 to 2
quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90 );
assertEqual( ans.coeff, chan.coeff );
c1 = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90 );
assertEqual( c1.coeff, chan.coeff );

%% Type handling: integer classes for the 1-based index i_freq
c5 = quadriga_lib.gbsm_channel( tx, rx, rays, [], int32(2), -90 );
assertEqual( quadriga_lib.gbsm_channel( tx, rx, rays, [], uint8(2), -90 ), c5 );
assertEqual( c5.coeff, c4.coeff );

%% Errors
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, [], [], 0, [], [], [], [], [], [], 1 ), ...
    'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, [], [], 0, [], [], [], [], [], [ 1; 2 ] ), ...
    'Input ''ray_loss_dB'' must have ' );
assert_throws( @() out3( tx, rx, rays ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, [ rays, rays ] ), ...
    'Input ''rays'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, [], 0 ), ...
    'Input ''i_freq'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, [], 3 ), ...
    'Input ''i_freq'' is out of range for 2 frequencies.' );
c1 = quadriga_lib.gbsm_channel( tx, rx, rays, [], [], -90, tx_pos', rx_pos' );     % [1, 3] rows
assertEqual( c1.coeff, chan.coeff );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, [], [], 0, [], rx_pos(1:2) ), ...
    'Input ''rx_pos'' must have 3 rows.' );
assert_throws( @() quadriga_lib.gbsm_channel( tx, rx, rays, { 'phase', 'drift' } ), ...
    'Flags ''phase'' and ''drift'' cannot be combined.' );
bad = tx;
bad.e_theta = bad.e_theta(:, 1:2);
assert_throws( @() quadriga_lib.gbsm_channel( bad, rx, rays ), 'Input ''tx_array'' is not valid: ' );


%% Visibility regions in the ray struct (TR 38.901 clause 7.6.14.1.3) at a Tx panel of 4 x 4 elements
panel = quadriga_lib.generate_antenna( '3gpp', 10, 3.5e9, [], [4, 4] );
n_ray = numel( rays.delay );
r_full = rays;
r_full.vis_region = ones( 4, n_ray, 2 );
r_corner = rays;
r_corner.vis_region = repmat( [ 1.5; 1; 0.3; 0.3 ], [ 1, n_ray, 2 ] );
c0 = quadriga_lib.gbsm_channel( panel, rx, rays, [], [], -90 );
c1 = quadriga_lib.gbsm_channel( panel, rx, r_full, [], [], -90 );
c2 = quadriga_lib.gbsm_channel( panel, rx, r_corner, [], [], -90 );
assertElementsAlmostEqual( c1.coeff, c0.coeff, 'absolute', 1e-14 );
assertTrue( max( abs( c2.coeff(:) - c0.coeff(:) ) ) > 1e-3 * max( abs( c0.coeff(:) ) ) );

%% The layout flag 'sns' reaches the rays through the layout struct
L = quadriga_lib.generate_layout( 'UMi', 1, 3.5e9, [], 0, [], [], [], [], [], [], [], [], [], 1 );
L = quadriga_lib.init_link_states( L, '38.901', { 'sns' } );
assertTrue( L.links.sns );
rl = quadriga_lib.generate_rays( L );
assertEqual( size( rl{1}(1).vis_region, 1 ), 4 );

%% The layout flag 'nearfield' reaches the rays through the layout struct, nf_scale passes through a rays struct
L = quadriga_lib.init_link_states( L, '38.901', { 'nearfield' } );
assertTrue( L.links.nearfield );
rl = quadriga_lib.generate_rays( L );
assertEqual( size( rl{1}(1).nf_scale ), [ numel( rl{1}(1).delay ), 1 ] );
rs = quadriga_lib.ssf_scatterers( rl{1}(1) );
assertEqual( rs.nf_scale, rl{1}(1).nf_scale );
r_pw = rl{1}(1);
r_pw.nf_scale = [];
c_nf = quadriga_lib.gbsm_channel( panel, rx, rl{1}(1) );                       % nf_scale is read from the struct
c_pw = quadriga_lib.gbsm_channel( panel, rx, r_pw );
assertTrue( max( abs( c_nf.coeff(:) - c_pw.coeff(:) ) ) > 1e-3 * max( abs( c_pw.coeff(:) ) ) );

end

% Request 3 outputs so that the output-count guard fires
function out3(varargin)
[~, ~, ~] = quadriga_lib.gbsm_channel( varargin{:} ); %#ok<ASGLU>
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