% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_set_antenna
% MEX interface test for quadriga_lib.set_antenna.
% Scope: argument and output handling, 1-based node indices, the argument struct, a QDANT file, the antenna lists of the layout,
% error paths.
% The renumbering of the antennas, the bands and the evaluation rules are tested in the Catch2 suite (test_set_antenna.cpp).

%% Setup: 2 Tx sites and 2 Rx terminals without antennas, two bands; a QDANT file with two entries
fn_tx = 'test_set_antenna_tx.csv';
fn_rx = 'test_set_antenna_rx.csv';
fn_q = 'test_set_antenna.qdant';
cleanup = onCleanup( @() delete_files( { fn_tx, fn_rx, fn_q } ) ); %#ok<NASGU>
write_text( fn_tx, 'name,x,y,z\nA,0,0,25\nB,500,0,25\n' );
write_text( fn_rx, 'name,x,y,z\nU1,10,20,1.5\nU2,30,40,1.5\n' );
L = quadriga_lib.layout_csv_read( fn_tx, fn_rx, [ 2e9, 3.5e9 ] );
assertEqual( L.tx.i_antenna, uint32( [ 0; 0 ] ) );
quadriga_lib.qdant_write( fn_q, quadriga_lib.generate_antenna( 'omni', 30 ), 1 );
quadriga_lib.qdant_write( fn_q, quadriga_lib.generate_antenna( 'dipole', 30 ), 2 );

%% Basic call: a 3GPP panel of 2 x 2 x 1 x 2 elements for all Tx nodes
L2 = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [ 2, 2, 1, 2 ] ) );
assertEqual( L2.tx.i_antenna, uint32( [ 1; 1 ] ) );                             % one shared entry; 1-based, 0 = generic antenna
assertEqual( L2.rx.i_antenna, uint32( [ 0; 0 ] ) );
assertEqual( L2.antenna_cols, { 'antenna'; 'panel' } );
assertEqual( L2.antenna_args, { { '3GPP,"2,2,1,2"' } } );
assertEqual( size( L2.antenna ), [ 1, 1 ] );
assertEqual( size( L2.antenna{1} ), [ 1, 2 ] );                                 % an array spaced in wavelengths: one per band
assertEqual( size( L2.antenna{1}(2).element_pos ), [ 3, 8 ] );
assertEqual( L.tx.i_antenna, uint32( [ 0; 0 ] ) );                              % the input stays unchanged
assertTrue( isempty( L.antenna ) );

%% A logical mask is not an index list (true would be read as node 1); the shared index reader rejects it
assert_throws( @() quadriga_lib.set_antenna( L, 'omni', [], { 'rx', 'evaluate' }, true( 1, 2 ) ), ...
    'Input ''i_node'' must hold 1-based indices, not a logical mask; use find(mask).' );
assert_throws( @() quadriga_lib.set_orientation( L.rx, [], logical( [ 1 0 ] ) ), ...
    'Input ''i_node'' must hold 1-based indices, not a logical mask; use find(mask).' );

%% Optional inputs: flags 'rx' and 'evaluate', 1-based nodes, a band
L3 = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [ 2, 2, 1, 2 ] ), { 'rx', 'evaluate' }, 2 );
assertEqual( L3.rx.i_antenna, uint32( [ 0; 1 ] ) );
assertEqual( L3.tx.i_antenna, uint32( [ 0; 0 ] ) );
L4 = quadriga_lib.set_antenna( L, 'dipole', [], [], [], 2e9 );                 % one band: a line per band
assertEqual( L4.antenna_args, { { '2e9,dipole'; '3.5e9,xpol' } } );            % the other band keeps the generic antenna
assertEqual( size( L4.antenna{1}(2).e_theta, 3 ), 2 );
L4 = quadriga_lib.set_antenna( L4, '3GPP', struct( 'panel', [ 2, 2, 1, 2 ] ), [], [], 3.5e9 );
assertEqual( L4.antenna_args, { { '2e9,dipole,'; '3.5e9,3GPP,"2,2,1,2"' } } );
assertEqual( size( L4.antenna{1}(2).element_pos ), [ 3, 8 ] );
L5 = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [ 2, 2, 1, 2 ] ), {}, [], NaN );   % no evaluation
assertEqual( size( L5.antenna ), [ 0, 1 ] );
assertEqual( L5.tx.i_antenna, uint32( [ 1; 1 ] ) );
assertEqual( L5.antenna_args, L2.antenna_args );
L6 = quadriga_lib.set_antenna( L2, 'none', [], [], 1 );                         % no antenna for the first node
assertEqual( L6.tx.i_antenna, uint32( [ 0; 1 ] ) );
L7 = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', single( [ 2; 2; 1; 2 ] ), 'center_freq', 3.5e9 ) );   % the band in args
assertEqual( L7.antenna_args, { { '2e9,xpol,'; '3.5e9,3GPP,"2,2,1,2"' } } );   % the other band keeps the generic antenna

%% A QDANT file: entry 1 by default, the entry in args, a band, no evaluation
F = strrep( fullfile( pwd, fn_q ), '\', '/' );                                  % normalised absolute path
r2 = quadriga_lib.qdant_read( fn_q, 2 );
Q1 = quadriga_lib.set_antenna( L, fn_q );
assertEqual( Q1.tx.i_antenna, uint32( [ 1; 1 ] ) );
assertEqual( Q1.antenna_cols, { 'antenna'; 'qdant_file'; 'qdant_id' } );
assertEqual( Q1.antenna_args, { { [ 'qdant,', F, ',1' ] } } );
assertEqual( size( Q1.antenna{1} ), [ 1, 1 ] );                                 % one array for all bands
Q2 = quadriga_lib.set_antenna( L, fn_q, struct( 'id', uint8( 2 ) ), { 'rx', 'evaluate' }, 2 );
assertEqual( Q2.rx.i_antenna, uint32( [ 0; 1 ] ) );
assertEqual( Q2.antenna_args, { { [ 'qdant,', F, ',2' ] } } );
assertEqual( Q2.antenna{1}.e_theta, r2.e_theta );
Q3 = quadriga_lib.set_antenna( L, fn_q, struct( 'id', 2 ), [], [], 3.5e9 );    % one band: the other keeps the generic antenna
assertEqual( Q3.antenna_args, { { '2e9,xpol,,'; [ '3.5e9,qdant,', F, ',2' ] } } );
Q4 = quadriga_lib.set_antenna( L, fn_q, [], {}, [], NaN );
assertEqual( Q4.antenna_args, Q1.antenna_args );
assertTrue( isempty( Q4.antenna ) );                                            % not evaluated

%% Index form: entries of the layout by their 1-based index, 0 = generic antenna
L9 = quadriga_lib.set_antenna( L2, 'dipole', [], { 'rx', 'evaluate' }, 1 );    % entry 2 for Rx node 1
assertEqual( L9.rx.i_antenna, uint32( [ 2; 0 ] ) );
L10 = quadriga_lib.set_antenna( L9, 1, 'rx', 2 );                              % entry 1 (the 3GPP panel) for Rx node 2
assertEqual( L10.rx.i_antenna, uint32( [ 2; 1 ] ) );
assertEqual( L10.antenna_args, L9.antenna_args );
L11 = quadriga_lib.set_antenna( L9, uint8( [ 0; 2 ] ), {}, [ 2, 1 ] );          % one per node, in the order of i_node
assertEqual( L11.tx.i_antenna, uint32( [ 1; 0 ] ) );                            % renumbered: the 3GPP panel is unused
assertEqual( L11.antenna_args, { { 'dipole' } } );
L12 = quadriga_lib.set_antenna( L9, [], 'rx' );                                % empty: the generic antenna
assertEqual( L12.rx.i_antenna, uint32( [ 0; 0 ] ) );
L13 = quadriga_lib.set_antenna( L9, 2, {}, 1, 3.5e9 );                        % one band of Tx node 1 from entry 2
assertEqual( L13.antenna_args{ L13.tx.i_antenna(1) }, { '2e9,3GPP,"2,2,1,2"'; '3.5e9,dipole,' } );

%% grip: one array per band, also for one location; not for the CPE
G = quadriga_lib.set_antenna( L, '3GPP-UT', struct( 'res', 30, 'locations', 4, 'grip', 1 ), { 'rx', 'evaluate' } );
assertEqual( G.antenna_cols, { 'antenna'; 'res'; 'locations'; 'grip' } );
assertEqual( G.antenna_args, { { '3GPP-UT,30,4,1' } } );
assertEqual( size( G.antenna{1} ), [ 1, 2 ] );
ref = quadriga_lib.generate_antenna( '3GPP-UT', 30, 3.5e9, [], [], [], [], [], [], [], 4, 1 );
assertElementsAlmostEqual( G.antenna{1}(2).e_theta, ref.e_theta, 'absolute', 1e-12 );
assert_throws( @() quadriga_lib.set_antenna( L, '3GPP-CPE', struct( 'grip', 1 ), 'rx', [], NaN ), ...
    'the argument ''grip'' is not used by the antenna type ''3GPP-CPE''' );                                        % C++
assert_throws( @() quadriga_lib.set_antenna( L, '3GPP-UT', struct( 'grip', 1.5 ), 'rx', [], NaN ), ...
    '''grip'' must be an integer from 0 to 3.' );                                                                  % C++

%% Outputs: none
quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [ 2, 2, 1, 2 ] ) );
assertTrue( isequaln( ans, L2 ) );

%% Type handling: single and uint8 arguments, a column of nodes
L8 = quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', single( [ 2, 2, 1, 2 ] ) ), [], uint8( [ 1; 2 ] ), single( NaN ) );
assertTrue( isequaln( L8, L2 ) );

%% Errors
assert_throws( @() quadriga_lib.set_antenna( L, '3GPP', struct( 'panel', [4, 4, 1, 2], 'ports', [1, 1], 'steer', reshape([10, 20], 1, 1, 2) ) ), ...
    'must be a matrix (at most 2 dimensions).' );
assert_throws( @() quadriga_lib.set_antenna( L ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.set_antenna( L, 1, {}, [], NaN, true ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.set_antenna( L2, -1 ), 'i_antenna' );
assert_throws( @() quadriga_lib.set_antenna( L2, 2 ), 'Input ''i_antenna'' has an entry larger than the number of antennas (1).' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L2, 0, {}, [], 2e9 ), 'Input ''i_antenna'': the generic antenna (0) applies to all bands.' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L, 'dipole', [], [], [], NaN, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( L, 'dipole' ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.set_antenna( 1, 'dipole' ), 'Input ''layout_in'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.set_antenna( L, 'dipole', 5 ), 'Input ''args'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.set_antenna( L, 'dipole', [], [], 0 ), 'Entries in ''i_node'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.set_antenna( L, 'dipole', [], [], 3 ), 'Input ''i_node'' has an index outside the nodes of the Tx side.' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L, '3GPP', struct( 'foo', 1 ) ), 'Input ''args'' has the unknown argument ''foo''.' );               % C++
assert_throws( @() quadriga_lib.set_antenna( L, 'dipole', struct( 'panel', [ 2, 2, 1, 2 ] ) ), 'is not used by the antenna type ''dipole''' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L, 'nope' ), 'Input ''type'' must be an antenna type of generate_antenna' );                       % C++
assert_throws( @() quadriga_lib.set_antenna( L, 'no_such_file.qdant' ), 'QDANT file ''no_such_file.qdant'' does not exist or is not a file.' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L, fn_q, struct( 'id', 0 ) ), 'Input ''args'': ''id'' must be an integer between 1 and 2147483647.' );   % C++
assert_throws( @() quadriga_lib.set_antenna( L, fn_q, struct( 'res', 30 ) ), 'Input ''args'': a QDANT file takes only ''id'' (''res'').' );   % C++

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.set_antenna( varargin{:} ); %#ok<ASGLU>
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

% Write a text file; escapes such as \n in the text are converted by fprintf (the texts hold no percent signs)
function write_text(fn, text)
fid = fopen(fn, 'w');
fprintf(fid, text);
fclose(fid);
end

% Delete the files that exist
function delete_files(files)
for n = 1 : numel(files)
    if exist(files{n}, 'file')
        delete(files{n});
    end
end
end
